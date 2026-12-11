"""根据浮点范围统计，统一生成逐 BUF 特征及逐输出通道权重的小数位。"""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "export"))
from schema import dump_json, load_json, read_csv, read_statistics

import hashlib
import os
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "export"))
from scheme import CONFIG_FILE, NO_PARAMS, graph, load_config, validate_config


def select_weight_fractions(reports, images, weights_hash):
    """核对各图的融合权重统计，仅按一份完整通道表确定 Fw。"""
    if not images:
        raise ValueError("分析报告没有图片记录")
    reference = None
    for image in images:
        directory = reports / image["id"]
        manifest = load_json((directory / "manifest.json").read_text(encoding="utf-8"))
        if manifest["weights_sha256"] != weights_hash:
            raise ValueError(f"{image['id']} 的逐通道统计与当前权重不匹配")
        counts = {}
        for row in read_csv(directory / "parameters.csv"):
            if row["kind"] != "bias":
                continue
            buf, count = int(row["buffer"]), int(row["count"])
            if buf in counts or row["channel"] != "all" or count <= 0:
                raise ValueError(f"{image['id']} 的 BUF{buf} 输出通道统计无效")
            counts[buf] = (row["layer"], count)
        if set(counts) != set(range(1, 66)) - set(NO_PARAMS):
            raise ValueError(f"{image['id']} 缺少或多出卷积 BUF 的输出通道统计")
        channels = {}
        for row in read_csv(directory / "weight_channels.csv"):
            if row["kind"] != "weight":
                continue
            buf, channel = int(row["buffer"]), int(row["channel"])
            peak = float(row["absolute_maximum"])
            if (buf not in counts or row["layer"] != counts[buf][0] or
                    not 0 <= channel < counts[buf][1] or (buf, channel) in channels or
                    not np.isfinite(peak) or peak < 0):
                raise ValueError(f"{image['id']} 的 BUF{buf}/通道{channel} 权重统计无效")
            channels[buf, channel] = peak
        for buf, (_, count) in counts.items():
            if any((buf, channel) not in channels for channel in range(count)):
                raise ValueError(f"{image['id']} 的 BUF{buf} 缺少权重通道统计")
        if reference is None:
            reference = (counts, channels)
        elif (counts, channels) != reference:
            raise ValueError(f"{image['id']} 的融合权重统计与其他图片不一致")
    counts, channels = reference
    fractions = [[] for _ in range(66)]
    for buf, (_, count) in counts.items():
        peak = np.asarray([channels[buf, channel] for channel in range(count)], dtype=np.float64)
        fw = np.full(count, 7, dtype=np.int64)
        active = peak > 0
        fw[active] = np.floor(np.log2(127.0 / peak[active])).astype(np.int64)
        if np.any((fw < 0) | (fw > 15)):
            raise ValueError(f"BUF{buf} 的权重小数位超出当前 RTL 支持的 0..15")
        fractions[buf] = fw.tolist()
    return fractions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=ROOT / "analysis/reports")
    parser.add_argument("--out", type=Path, default=CONFIG_FILE)
    args = parser.parse_args()
    config = load_config(require_weights=False)
    run = load_json((args.reports / "manifest.json").read_text(encoding="utf-8"))
    if run["status"] != "complete":
        raise ValueError("分析尚未完成")
    weights_hash = hashlib.sha256((ROOT / "model.pt").read_bytes()).hexdigest()
    if run["weights_sha256"] != weights_hash:
        raise ValueError("范围分析使用的权重与当前 checkpoint 不一致")
    config["calibration_weights_sha256"] = weights_hash
    report_manifest = (args.reports / "manifest.json").resolve()
    try:
        calibration_path = os.path.relpath(report_manifest, args.out.resolve().parent)
    except ValueError:  # Windows 跨盘输出时保留绝对路径。
        calibration_path = str(report_manifest)
    config["calibration_manifest"] = Path(calibration_path).as_posix()
    rows = {b: [] for b in range(66)}
    for item in run["images"]:
        for row in read_statistics(args.reports / item["id"]):
            if row["buf"] and row["stage"] in ("output", "branch_output"):
                rows[int(row["buf"])].append(row)
    parent = list(range(66))
    def find(b):
        while parent[b] != b:
            b = parent[b]
        return b
    def join(a, b):
        parent[find(a)] = find(b)
    sources, skip = graph()
    for b, src in sources.items():
        for s in src[1:]:
            join(src[0], s)
        if b in skip:
            join(b, skip[b])
        if b in (33,34,35,38,45):
            join(b, src[0])
    for b in range(1, 63):
        group = [x for k in range(1, 63) if find(k) == find(b) for x in rows[k]]
        candidates = [f for f in range(8) if group and
                      max(float(x[f"f{f}_clip_pct"]) for x in group) <= config["activation_clip_budget_pct"]]
        if not candidates:
            raise ValueError(f"BUF{b} 连通组没有满足裁剪预算的格式")
        config["buf_frac"][b] = max(candidates)
    config["buf_frac"][0] = 7
    config["buf_frac"][63:] = [2, 2, 2]
    config["weight_fractions"] = select_weight_fractions(args.reports, run["images"], weights_hash)
    validate_config(config)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump_json(config, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
