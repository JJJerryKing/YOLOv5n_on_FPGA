"""统计融合 BN 后的浮点 YOLOv5n 权重及特征，为选择量化方案提供依据。

单图示例：python analysis/ranges.py --images datasets/evaluation/images/bus.jpg --out-dir analysis/example
十图分别分析请使用 dataset.py；本脚本的多图输入会聚合统计。
极值、均值、标准差和候选裁剪率使用全量数据，分位数使用有界抽样。
本脚本不执行定点网络仿真，也不修改权重、量化参数或 RTL。
"""
import argparse
import hashlib
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "export"))
from schema import dump_json, write_statistics


import cv2
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


class RangeStats:
    """流式精确统计；分位数样本与全量统计明确分开。"""

    def __init__(self, rng, sample_size, samples_per_image, fracs):
        self.rng = rng
        self.sample_size = sample_size
        self.samples_per_image = samples_per_image
        self.fracs = fracs
        self.rows = {}

    def add(self, buf, name, stage, tensor):
        values = tensor.detach().float().cpu().numpy()
        key = (buf, name, stage)
        shape = tuple(values.shape)
        x = values.reshape(-1)
        if not np.isfinite(x).all():
            raise ValueError(f"{key} 包含 NaN/Inf，停止统计")
        row = self.rows.setdefault(key, {
            "count": 0, "calls": 0, "min": float("inf"), "max": -float("inf"),
            "mean": 0.0, "m2": 0.0, "shape": shape,
            "clipped": {f: 0 for f in self.fracs},
            "sample": np.empty(0, dtype=np.float32), "priority": np.empty(0),
            "sample_candidates": 0,
        })
        if shape != row["shape"]:
            raise ValueError(f"{key} 的形状发生变化；请使用相同输入尺寸")
        mean = float(np.mean(x, dtype=np.float64))
        var = float(np.var(x, dtype=np.float64))
        total = row["count"] + x.size
        delta = mean - row["mean"]
        row["m2"] += var * x.size + delta * delta * row["count"] * x.size / total
        row["mean"] += delta * x.size / total
        row["count"] = total
        row["calls"] += 1
        row["min"] = min(row["min"], float(x.min()))
        row["max"] = max(row["max"], float(x.max()))
        for frac in self.fracs:
            q = np.rint(x.astype(np.float64) * (2.0 ** frac))
            row["clipped"][frac] += int(np.count_nonzero((q < -128) | (q > 127)))
        n = min(x.size, self.samples_per_image)
        sample = x if n == x.size else x[self.rng.choice(x.size, n, replace=False)]
        row["sample_candidates"] += n
        sample = np.concatenate((row["sample"], sample))
        priority = np.concatenate((row["priority"], self.rng.random(n)))
        if sample.size > self.sample_size:
            keep = np.argpartition(priority, self.sample_size - 1)[:self.sample_size]
            sample, priority = sample[keep], priority[keep]
        row["sample"], row["priority"] = sample, priority

    def export(self):
        result = []
        for (buf, name, stage), row in self.rows.items():
            sample = row["sample"]
            item = {
                "buf": buf, "layer": name, "stage": stage,
                "shape": "x".join(map(str, row["shape"])),
                "calls": row["calls"], "count": row["count"],
                "min": row["min"], "max": row["max"],
                "abs_max": max(abs(row["min"]), abs(row["max"])),
                "mean": row["mean"], "std": (row["m2"] / row["count"]) ** 0.5,
                "percentile_sample_count": sample.size,
                "percentile_candidate_count": row["sample_candidates"],
            }
            for p in (99, 99.9, 99.99):
                item[f"abs_p{p}_approx"] = float(np.percentile(np.abs(sample), p))
            for frac in self.fracs:
                item[f"f{frac}_clipped"] = row["clipped"][frac]
                item[f"f{frac}_clip_pct"] = 100.0 * row["clipped"][frac] / row["count"]
            result.append(item)
        return result


def weight_stats(buf, name, kind, channel, values):
    """权重和偏置直接精确统计；legacy 字段诊断旧 F7/F14 格式。"""
    x = values.detach().double().cpu().numpy().reshape(-1)
    if not np.isfinite(x).all():
        raise ValueError(f"{name}/{kind} 包含 NaN/Inf")
    row = {"buf": buf, "layer": name, "kind": kind, "channel": channel,
           "count": x.size, "min": float(x.min()), "max": float(x.max()),
           "abs_max": float(np.abs(x).max()), "mean": float(x.mean()),
           "std": float(x.std())}
    for p in (99, 99.9, 99.99):
        row[f"abs_p{p}"] = float(np.percentile(np.abs(x), p))
    frac, low, high = (14, -(1 << 31), (1 << 31) - 1) if kind == "bias" else (7, -128, 127)
    q = np.rint(x * 2.0 ** frac)
    row["legacy_clipped"] = int(np.count_nonzero((q < low) | (q > high)))
    row["legacy_clip_pct"] = 100.0 * row["legacy_clipped"] / x.size
    return row


def preprocess(path):
    """640x640 letterbox，保留浮点 RGB/255；支持中文文件路径。"""
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"无法读取图片：{path}")
    h, w = image.shape[:2]
    ratio = min(640 / h, 640 / w)
    nw, nh = round(w * ratio), round(h * ratio)
    dw, dh = (640 - nw) / 2, (640 - nh) / 2
    image = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    image = cv2.copyMakeBorder(image, round(dh - 0.1), round(dh + 0.1),
                              round(dw - 0.1), round(dw + 0.1),
                              cv2.BORDER_CONSTANT, value=(114, 114, 114))
    rgb = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1))
    return torch.from_numpy(rgb).float().unsqueeze(0) / 255.0



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=ROOT / "model.pt")
    parser.add_argument("--images", type=Path, default=ROOT / "datasets/evaluation/images/bus.jpg")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-images", type=int, default=100)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--sample-size", type=int, default=32768)
    parser.add_argument("--samples-per-image", type=int, default=4096)
    parser.add_argument("--fracs", type=int, nargs="+", default=list(range(8)))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if min(args.max_images, args.sample_size, args.samples_per_image) <= 0:
        parser.error("图片数和抽样数量必须大于零")
    if not args.fracs or any(f < -16 or f > 24 for f in args.fracs):
        parser.error("候选小数位数必须在 -16..24 内")
    if not args.weights.is_file():
        parser.error(f"权重文件不存在：{args.weights}")
    if not args.images.exists():
        parser.error(f"图片路径不存在：{args.images}")
    files = ([args.images] if args.images.is_file() else
             sorted(p for p in args.images.rglob("*") if p.suffix.lower() in IMAGE_EXTS))
    files = files[:args.max_images]
    if not files:
        parser.error(f"没有找到图片：{args.images}")

    sys.path.insert(0, str(ROOT / "source"))
    sys.path.insert(0, str(ROOT / "export"))
    from parameters import iter_buf_ops
    from models.common import Bottleneck, Concat, Conv
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=False)
    model = (checkpoint.get("ema") or checkpoint["model"]).float().eval().fuse().eval()
    model.to(args.device)
    modules = dict(model.named_modules())
    ops = list(iter_buf_ops(model.model))
    if len(ops) != 65 or [c.out_channels for _, c in ops[-3:]] != [255] * 3:
        raise ValueError("模型不匹配当前 65 层、80 类 YOLOv5n BUF 映射")
    stats = RangeStats(np.random.default_rng(args.seed), args.sample_size,
                       args.samples_per_image, list(dict.fromkeys(args.fracs)))
    handles, weights, channels, pool_calls = [], [], [], {}

    def output_hook(buf, name, stage):
        def hook(module, inputs, output):
            stats.add(buf, name, stage, output)
        return hook

    def input_hook(buf, name):
        def hook(module, inputs):
            stats.add(buf, name, "conv_input", inputs[0])
        return hook

    for buf, (name, conv) in enumerate(ops, 1):
        if conv is None:
            if ".pool." in name:
                parent, j = name.rsplit(".pool.", 1)
                if int(j) != 0:
                    continue
                pool_calls[parent] = 0

                def pool_hook(module, inputs, output, parent=parent, first=buf):
                    j = pool_calls[parent]
                    if j >= 3:
                        raise ValueError(f"{parent} 池化调用次数超出三次")
                    stats.add(first + j, f"{parent}.pool.{j}", "output", output)
                    pool_calls[parent] += 1

                handles.append(modules[parent + ".m"].register_forward_hook(pool_hook))
            else:
                handles.append(modules[name].register_forward_hook(output_hook(buf, name, "output")))
            continue
        weights.append(weight_stats(buf, name, "weight", "all", conv.weight))
        if conv.bias is not None:
            weights.append(weight_stats(buf, name, "bias", "all", conv.bias))
        for ch in range(conv.out_channels):
            channels.append(weight_stats(buf, name, "weight", ch, conv.weight[ch]))
        handles.append(conv.register_forward_pre_hook(input_hook(buf, name)))
        wrapper = modules[name]
        if isinstance(wrapper, Conv):
            handles.append(conv.register_forward_hook(output_hook(buf, name, "pre_silu")))
            parent = modules.get(name.rsplit(".", 1)[0])
            residual = name.endswith(".cv2") and isinstance(parent, Bottleneck) and parent.add
            handles.append(wrapper.register_forward_hook(
                output_hook(buf, name, "branch_output" if residual else "output")))
            if residual:
                handles.append(parent.register_forward_hook(
                    output_hook(buf, name.rsplit(".", 1)[0], "output")))
        else:
            handles.append(conv.register_forward_hook(output_hook(buf, name, "output")))

    for name, module in modules.items():
        if isinstance(module, Concat):
            handles.append(module.register_forward_hook(output_hook("", name, "concat_output")))
    try:
        with torch.inference_mode():
            for i, path in enumerate(files, 1):
                for name in pool_calls:
                    pool_calls[name] = 0
                image = preprocess(path).to(args.device)
                stats.add(0, "input", "output", image)
                model(image)
                if any(n != 3 for n in pool_calls.values()):
                    raise ValueError("SPPF 池化调用次数与 BUF 映射不符")
                print(f"[{i}/{len(files)}] {path}", flush=True)
    finally:
        for handle in handles:
            handle.remove()

    features = stats.export()
    outputs = {row["buf"] for row in features if row["stage"] == "output"}
    if outputs != set(range(66)):
        raise ValueError(f"BUF 输出统计不完整，缺少：{set(range(66)) - outputs}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_statistics(args.out_dir, features, weights, channels)
    manifest = {
        "mode": "FP32, eval, BN fused; no simulated quantization",
        "weights": str(args.weights.resolve()),
        "weights_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        "images": [str(p.resolve()) for p in files], "input_shape": [1, 3, 640, 640],
        "preprocessing": "BGR to RGB; letterbox 114; divide by 255",
        "seed": args.seed, "sample_size": args.sample_size,
        "samples_per_image": args.samples_per_image, "candidate_fracs": args.fracs,
        "notes": [
            "特征极值、均值、标准差及候选格式裁剪率为全量统计，绝对值分位数为抽样估计。",
            "候选裁剪率按 round-to-nearest-even(x*2**F) 超出 [-128,127] 统计。",
            "pre_silu 含融合偏置；残差 BUF output 为相加后值，branch_output 为主支 SiLU 后值。",
            "不包含通道打包补零；此统计不是当前 INT8 RTL 的溢出实测或检测精度评估。",
        ],
    }
    (args.out_dir / "manifest.json").write_text(
        dump_json(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Reports: {args.out_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
