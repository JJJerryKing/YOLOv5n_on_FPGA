import argparse
import hashlib
import sys
from pathlib import Path
from schema import dump_json


import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))

from models.common import C3, SPPF, Concat, Conv
from models.yolo import Detect
from scheme import CONFIG_FILE, NO_PARAMS, config_hash, graph, load_config


PACK = 8


def iter_buf_ops(layers):
    """按 RTL 的 BUF1 至 BUF65 顺序展开模型。"""
    for idx, layer in enumerate(layers):
        name = f"model.{idx}"

        if isinstance(layer, Conv):
            yield name, layer.conv

        elif isinstance(layer, C3):
            yield f"{name}.cv1", layer.cv1.conv
            yield f"{name}.cv2", layer.cv2.conv
            for j, block in enumerate(layer.m):
                yield f"{name}.m.{j}.cv1", block.cv1.conv
                yield f"{name}.m.{j}.cv2", block.cv2.conv
            yield f"{name}.cv3", layer.cv3.conv

        elif isinstance(layer, SPPF):
            yield f"{name}.cv1", layer.cv1.conv
            for j in range(3):
                yield f"{name}.pool.{j}", None
            yield f"{name}.cv2", layer.cv2.conv

        elif isinstance(layer, nn.Upsample):
            yield name, None

        elif isinstance(layer, Detect):
            for j, conv in enumerate(layer.m):
                yield f"{name}.m.{j}", conv

        elif not isinstance(layer, Concat):
            raise ValueError(f"未识别的层 {name}: {type(layer).__name__}")


def pack_conv(conv, in_frac, fw):
    """严格按配置小数位量化，输出 PACK=8 权重、偏置和小数位字节。"""
    if conv.bias is None or conv.groups != 1:
        raise ValueError("当前导出器要求已融合偏置的普通卷积")

    w = conv.weight.detach().cpu().numpy()
    b = conv.bias.detach().cpu().numpy()
    cout, cin, kh, kw = w.shape
    og = (cout + PACK - 1) // PACK
    ig = (cin + PACK - 1) // PACK

    fw = np.asarray(fw)
    if fw.shape != (cout,) or fw.dtype.kind not in "iu" or np.any((fw < 0) | (fw > 15)):
        raise ValueError("配置权重小数位须与输出通道逐一对应，且为 0..15 的整数")
    fw = fw.astype(np.int64, copy=False)
    wi = np.rint(w.astype(np.float64) * np.exp2(fw[:, None, None, None]))
    clipped = np.count_nonzero((wi < -127) | (wi > 127))
    padded_w = np.zeros((og * PACK, ig * PACK, kh, kw), dtype=np.int8)
    padded_w[:cout, :cin] = np.clip(wi, -127, 127).astype(np.int8)

    # [og, out_lane, ig, in_lane, ky, kx]
    # -> [og, ig, ky, kx, out_lane, in_lane]
    tiles = padded_w.reshape(og, PACK, ig, PACK, kh, kw)
    weight_bytes = tiles.transpose(0, 2, 4, 5, 1, 3).tobytes()

    bi = np.rint(b.astype(np.float64) * np.exp2(in_frac + fw))
    if np.any((bi < -(1 << 31)) | (bi >= (1 << 31))):
        raise OverflowError("量化偏置超出 INT32 范围")

    padded_b = np.zeros(og * PACK, dtype="<i4")
    padded_b[:cout] = bi.astype("<i4")
    padded_fw = np.zeros(og * PACK, dtype=np.uint8)
    padded_fw[:cout] = fw
    return weight_bytes, padded_b.tobytes(), padded_fw.tobytes(), int(clipped), w.size, fw


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=ROOT / "model.pt")
    parser.add_argument("--ddr-base", required=True, type=lambda s: int(s, 0))
    parser.add_argument("--out-dir", type=Path, default=ROOT / "export/artifacts")
    parser.add_argument("--config", type=Path, default=CONFIG_FILE)
    args = parser.parse_args()
    config = load_config(args.config)
    if config.get("calibration_weights_sha256") != hashlib.sha256(args.weights.read_bytes()).hexdigest():
        raise ValueError("尺度配置的校准权重不匹配，请重新进行范围分析和尺度选择")
    sources, _ = graph()

    base = args.ddr_base
    if not 0 <= base < (1 << 32) or base % 8:
        raise ValueError("DDR 基址须为 32 位地址且按 8 字节对齐")

    ckpt = torch.load(args.weights, map_location="cpu", weights_only=False)
    with torch.no_grad():
        model = (ckpt.get("ema") or ckpt["model"]).float().eval().fuse().eval()

    ops = list(iter_buf_ops(model.model))
    no_params = [i for i, (_, conv) in enumerate(ops, 1) if conv is None]
    if len(ops) != 65 or no_params != NO_PARAMS:
        raise ValueError(f"模型与 RTL 状态表不匹配: {len(ops)=}, {no_params=}")
    if [conv.out_channels for _, conv in ops[-3:]] != [255, 255, 255]:
        raise ValueError("预期三个 80 类 Detect 卷积头，各输出 255 通道")

    image = bytearray()
    addr_table = ["0" * 24] * 66
    report = ["buffer\tlayer\tweight_address\tbias_address\tclipped_count\tweight_count\tinput_fraction\toutput_fraction\tminimum_fraction\tmaximum_fraction"]
    entries, frac_blocks = [], []
    channel_report = ["buffer\tchannel\tfraction_bits\taccumulator_fraction\tabsolute_maximum\tmean_absolute\tmaximum_absolute\tclipped_count"]

    for buf, (name, conv) in enumerate(ops, 1):
        if conv is None:
            continue

        in_frac = config["buf_frac"][sources[buf][0]]
        fw = config["weight_fractions"][buf]
        if len(fw) != conv.out_channels:
            raise ValueError(f"BUF{buf} 配置的权重小数位数量与模型输出通道不匹配")
        weights, bias, frac_data, clipped, count, fw = pack_conv(conv, in_frac, fw)
        wt_addr = base + len(image)
        image.extend(weights)
        bias_addr = base + len(image)
        image.extend(bias)

        entries.append({"buf": buf, "layer": name, "weight_addr": wt_addr, "bias_addr": bias_addr,
                        "in_frac": in_frac, "out_frac": config["buf_frac"][buf],
                        "cout": conv.out_channels, "padded_cout": len(frac_data), "weight_bytes": len(weights)})
        frac_blocks.append(frac_data)
        raw = conv.weight.detach().double().cpu().numpy()
        for c in range(conv.out_channels):
            quant = np.rint(raw[c] * 2.0 ** int(fw[c]))
            error = np.clip(quant, -127, 127) / 2.0 ** int(fw[c]) - raw[c]
            channel_report.append(f"BUF{buf}\t{c}\t{fw[c]}\t{in_frac+fw[c]}\t{np.abs(raw[c]).max()}"
                                  f"\t{np.abs(error).mean()}\t{np.abs(error).max()}\t{np.count_nonzero((quant < -127) | (quant > 127))}")
        report.append(
            f"BUF{buf}\t{name}\t0x{wt_addr:08X}\t0x{bias_addr:08X}"
            f"\t{clipped}\t{count}\t{in_frac}\t{config['buf_frac'][buf]}\t{fw.min()}\t{fw.max()}"
        )

    legacy_region_bytes = len(image)
    for entry, frac_data in zip(entries, frac_blocks):
        entry["wfrac_addr"] = base + len(image)
        image.extend(frac_data)
        addr_table[entry["buf"]] = f"{entry['weight_addr']:08X}{entry['bias_addr']:08X}{entry['wfrac_addr']:08X}"

    if base + len(image) > (1 << 32):
        raise OverflowError("参数镜像超出 32 位地址空间")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "parameters.bin").write_bytes(image)
    (args.out_dir / "addresses.mem").write_text(
        "\n".join(addr_table) + "\n", encoding="ascii"
    )
    (args.out_dir / "feature.tsv").write_text(
        "\n".join(report) + "\n", encoding="ascii"
    )
    (args.out_dir / "parameter.tsv").write_text("\n".join(channel_report) + "\n", encoding="utf-8")
    (args.out_dir / "fraction_bits.mem").write_text("".join(f"{f:02X}\n" for f in config["buf_frac"]), encoding="ascii")
    manifest = {"version": 2, "config_sha256": config_hash(args.config), "quant_config": config,
                "weights_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
                "ddr_base": base, "parameter_bytes": len(image), "end_exclusive": base + len(image),
                "weight_bias_region_bytes": legacy_region_bytes,
                "wfrac_bytes": len(image) - legacy_region_bytes, "param_map_bits": 96, "layers": entries}
    manifest["files"] = {name: hashlib.sha256((args.out_dir / name).read_bytes()).hexdigest()
                         for name in ("parameters.bin", "addresses.mem", "fraction_bits.mem")}
    (args.out_dir / "manifest.json").write_text(dump_json(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"DDR range: [0x{base:08X}, 0x{base + len(image):08X})")
    print(f"Size: {len(image)} bytes")


if __name__ == "__main__":
    main()
