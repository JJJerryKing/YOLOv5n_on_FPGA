#!/usr/bin/env python3
"""基于 LeNet v1.2 PC TCP 客户端改写的 YOLOv5n 单张图片推理工具。"""
import argparse
import hashlib
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "quantization/export"))
from schema import dump_json, load_json

import socket
import struct
import subprocess
from time import perf_counter

from yolo_input import prepare_input, save_png

# 与 PS_Ethernet/src/yolo_layout.h 中的当前模型布局对应。
MAGIC = b"Y5N1"
HEADER = struct.Struct("<4sII")
LOAD_PARAM, LOAD_INPUT, RUN_ONCE = 1, 2, 3
RESPONSE = 0x80000000
PARAM_BYTES = 1892816
INPUT_BYTES = 3276800
HEADS = ((63, 1638400), (64, 409600), (65, 102400))
ERRORS = {1: "PL AXI 错误，需要复位硬件",
          2: "PL 启动或推理超时，需要检查硬件并复位",
          3: "PS 尚未完整加载参数和输入"}
ROOT = Path(__file__).resolve().parent


def recv_exact(conn, length):
    """@brief TCP 是字节流，必须循环读取至指定长度。"""
    data = bytearray()
    while len(data) < length:
        part = conn.recv(min(length - len(data), 65536))
        if not part:
            raise ConnectionError(f"PS 提前关闭连接：尚缺 {length - len(data)} 字节")
        data.extend(part)
    return bytes(data)


def response_status(conn, command):
    """@brief 检查响应消息头和状态，返回尚未读取的负载长度。"""
    magic, reply, length = HEADER.unpack(recv_exact(conn, HEADER.size))
    if magic != MAGIC or reply != (command | RESPONSE):
        raise ValueError(f"响应头错误：{magic!r}, cmd=0x{reply:08X}")
    if length < 4 or length > 36 + sum(size for _, size in HEADS):
        raise ValueError(f"响应长度错误：{length}")
    status, = struct.unpack("<I", recv_exact(conn, 4))
    if status:
        raise RuntimeError(ERRORS.get(status, f"PS 错误码 {status}"))
    return length - 4


def upload(conn, command, payload):
    """@brief 提交一个装载请求并等待 PS 完成 DDR 缓存清理。"""
    conn.sendall(HEADER.pack(MAGIC, command, len(payload)))
    for offset in range(0, len(payload), 65536):
        conn.sendall(payload[offset:offset + 65536])
    if response_status(conn, command) != 0:
        raise ValueError("装载确认包含意外的负载")


def receive_result(conn, out_dir):
    """@brief 接收三路原始 logits，完整接收后才将临时文件改为正式文件。"""
    remaining = response_status(conn, RUN_ONCE)
    expected = 32 + sum(size for _, size in HEADS)
    if remaining != expected:
        raise ValueError(f"结果长度错误：{remaining}，应为 {expected}")
    elapsed_us, = struct.unpack("<Q", recv_exact(conn, 8))
    descriptors = tuple(struct.iter_unpack("<II", recv_exact(conn, 24)))
    if descriptors != HEADS:
        raise ValueError(f"Detect 缓冲区描述符错误：{descriptors}")
    for buf, size in descriptors:
        target = out_dir / {63: "fine.bin", 64: "medium.bin", 65: "coarse.bin"}[buf]
        partial = target.with_suffix(".partial")
        with partial.open("wb") as output:
            left = size
            while left:
                block = recv_exact(conn, min(left, 65536))
                output.write(block)
                left -= len(block)
        partial.replace(target)
    return elapsed_us


def decode_and_draw(args):
    """@brief 复用当前 logits 解码程序，并将检测框映射到原始图片。"""
    decoder = ROOT / "decode.py"
    subprocess.run(
        [sys.executable, str(decoder), "--dump-dir", str(args.out_dir),
         "--report", str(args.out_dir / "input.json"),
         "--quant-manifest", str(args.out_dir / "manifest.json"),
         "--out", str(args.out_dir / "detections.json"),
         "--conf", str(args.conf), "--iou", str(args.iou)],
        check=True
    )
    import cv2
    import numpy as np

    bgr = cv2.imdecode(np.fromfile(args.image, dtype=np.uint8), cv2.IMREAD_COLOR)
    detections = load_json((args.out_dir / "detections.json").read_text(encoding="utf-8"))
    for detection in detections:
        x1, y1, x2, y2 = map(round, detection["xyxy"])
        cv2.rectangle(bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f'{detection["class_id"]}: {detection["confidence"]:.3f}'
        cv2.putText(bgr, label, (x1, max(15, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    save_png(args.out_dir / "detections.png", bgr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="本地图片，PC 完成 letterbox 和量化")
    parser.add_argument("--ip", default="10.4.162.19", help="PS 静态 IP")
    parser.add_argument("--port", type=int, default=6001)
    parser.add_argument("--params", type=Path,
                        default=ROOT / "quantization/export/artifacts/parameters.bin")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--timeout", type=float, default=4000,
                        help="socket 等待超时秒数；当前 PL 为串行 DDR 调度")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--no-decode", action="store_true", help="只保存三路 logits")
    parser.add_argument("--prepare-only", action="store_true", help="只生成输入，不连接硬件")
    args = parser.parse_args()
    if args.timeout <= 0 or not (0 <= args.conf <= 1 and 0 <= args.iou <= 1):
        parser.error("timeout 必须为正数，conf/iou 必须处于 [0,1]")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    quant_path = args.params.with_name("manifest.json")
    quant = load_json(quant_path.read_text(encoding="utf-8"))
    if quant["version"] != 2 or quant["parameter_bytes"] != PARAM_BYTES:
        raise ValueError("参数清单版本或长度与当前 PS 不匹配")
    payload, info, letterbox = prepare_input(args.image, quant["quant_config"], quant["config_sha256"])
    (args.out_dir / "manifest.json").write_text(dump_json(quant, indent=2), encoding="utf-8")
    if len(payload) != INPUT_BYTES:
        raise ValueError("输入大小与当前模型不符")
    (args.out_dir / "input.bin").write_bytes(payload)
    (args.out_dir / "input.json").write_text(
        dump_json(info, indent=2, ensure_ascii=False), encoding="utf-8")
    save_png(args.out_dir / "input.png", letterbox)
    if args.prepare_only:
        print(f"输入已生成：{args.out_dir.resolve()}，{len(payload)} 字节")
        return

    params = args.params.read_bytes()
    if hashlib.sha256(params).hexdigest() != quant["files"]["parameters.bin"]:
        raise ValueError("参数镜像与量化清单摘要不匹配")
    if len(params) != PARAM_BYTES:
        raise ValueError(f"参数大小错误：{len(params)}，当前 PS 要求 {PARAM_BYTES}")
    start = perf_counter()
    with socket.create_connection((args.ip, args.port), timeout=min(args.timeout, 30)) as conn:
        conn.settimeout(args.timeout)
        upload(conn, LOAD_PARAM, params)
        print(f"参数加载完成：{len(params)} 字节", flush=True)
        upload(conn, LOAD_INPUT, payload)
        print("输入加载完成，启动一次推理……", flush=True)
        conn.sendall(HEADER.pack(MAGIC, RUN_ONCE, 0))
        elapsed_us = receive_result(conn, args.out_dir)
    run = {
        **info, "ps_ip": args.ip,
        "parameter_sha256": hashlib.sha256(params).hexdigest(),
        "pl_inference_us": elapsed_us,
        "transfer_and_inference_seconds": perf_counter() - start,
        "outputs": {{63: "fine.bin", 64: "medium.bin", 65: "coarse.bin"}[buf]: size for buf, size in HEADS},
    }
    (args.out_dir / "run.json").write_text(
        dump_json(run, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"PL 推理耗时：{elapsed_us / 1000:.3f} ms；logits：{args.out_dir.resolve()}")
    if not args.no_decode:
        decode_and_draw(args)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"推理失败：{error}", file=sys.stderr)
        sys.exit(1)
