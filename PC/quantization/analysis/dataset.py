"""对固定数据集逐图执行范围分析，报告按图片编号隔离。

在 PC/quantization 下运行：python analysis/dataset.py
重复分析请用 --out-dir 指定新的目录，以保留历史结果。
"""
import argparse
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "export"))
from schema import dump_json, load_json, read_statistics, write_index_rows

import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.write_text(dump_json(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_index(path, rows):
    write_index_rows(path, rows)


def check_reports(directory, image, weights_hash):
    """检查单图结果完整性，不混入其他图片或权重的报告。"""
    manifest = load_json((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest["images"] != [str(image.resolve())]:
        raise ValueError("报告没有唯一对应当前图片")
    if manifest["weights_sha256"] != weights_hash:
        raise ValueError("报告权重摘要不一致")
    outputs = [row for row in read_statistics(directory) if row["stage"] == "output"]
    if {int(row["buf"]) for row in outputs} != set(range(66)) or len(outputs) != 66:
        raise ValueError("缺少或重复 BUF0..BUF65 输出统计")
    if any(int(row["calls"]) != 1 for row in outputs):
        raise ValueError("报告包含多次推理的混合统计")
    for name in ("parameters.csv", "weight_channels.csv"):
        if (directory / name).stat().st_size == 0:
            raise ValueError(f"空报告：{name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "datasets/evaluation/manifest.json")
    parser.add_argument("--weights", type=Path, default=ROOT / "model.pt")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "analysis/reports")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--sample-size", type=int, default=32768)
    parser.add_argument("--samples-per-image", type=int, default=4096)
    parser.add_argument("--fracs", type=int, nargs="+", default=list(range(8)))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if min(args.threads, args.sample_size, args.samples_per_image) <= 0:
        parser.error("线程数与抽样数量必须大于零")
    if not args.fracs or any(f < -16 or f > 24 for f in args.fracs):
        parser.error("候选小数位数必须在 -16..24 内")
    if args.out_dir.exists():
        parser.error("输出目录已存在，请用 --out-dir 指定新的目录")
    analysis_script = Path(__file__).resolve().with_name("ranges.py")
    for required in (analysis_script, ROOT / "export/parameters.py",
                     ROOT / "export/scheme.py", ROOT / "source/models/common.py",
                     ROOT / "source/models/yolo.py", args.manifest, args.weights):
        if not required.is_file():
            parser.error(f"缺少分析依赖文件：{required}")
    dataset_path = args.manifest.resolve()
    dataset = load_json(dataset_path.read_text(encoding="utf-8"))
    records = dataset["images"]
    if not records or len(records) != dataset["image_count"]:
        parser.error("数据集图片数量与清单不一致")
    ids = [record["id"] for record in records]
    if len(set(ids)) != len(ids) or any(not key or Path(key).name != key or key in (".", "..") for key in ids):
        parser.error("图片编号须唯一且不包含路径")
    images = []
    for record in records:
        image = (dataset_path.parent / record["file"]).resolve()
        if not image.is_relative_to(dataset_path.parent) or sha256(image) != record["sha256"]:
            parser.error(f"图片路径或摘要不匹配：{record['id']}")
        images.append(image)
    weights = args.weights.resolve()
    weights_hash = sha256(weights)
    args.out_dir.mkdir(parents=True)
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
               PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    run = {
        "dataset_manifest": str(dataset_path), "dataset_manifest_sha256": sha256(dataset_path),
        "weights": str(weights), "weights_sha256": weights_hash,
        "analysis_script_sha256": sha256(analysis_script),
        "python": sys.executable, "python_version": sys.version, "device": "cpu",
        "threads": args.threads, "sample_size": args.sample_size,
        "samples_per_image": args.samples_per_image, "candidate_fracs": args.fracs,
        "seed": args.seed, "mode": "FP32 BN-fused; isolated per-image analysis; no RTL execution",
        "started_at": datetime.now(timezone.utc).isoformat(), "status": "running",
        "images": [{"id": record["id"], "sha256": record["sha256"]} for record in records],
    }
    write_json(args.out_dir / "manifest.json", run)
    rows = [{"id": record["id"], "image": str(image), "reports": record["id"],
             "status": "pending", "seconds": "", "error": ""}
            for record, image in zip(records, images)]
    write_index(args.out_dir / "index.csv", rows)
    for i, (row, image) in enumerate(zip(rows, images), 1):
        directory = args.out_dir / row["id"]
        directory.mkdir()
        command = [sys.executable, "-B", str(analysis_script),
                   "--weights", str(weights), "--images", str(image), "--max-images", "1",
                   "--out-dir", str(directory.resolve()), "--device", "cpu",
                   "--sample-size", str(args.sample_size), "--samples-per-image", str(args.samples_per_image),
                   "--seed", str(args.seed), "--fracs", *map(str, args.fracs)]
        row["status"] = "running"
        write_index(args.out_dir / "index.csv", rows)
        print(f"[{i}/{len(rows)}] {row['id']} running", flush=True)
        started = time.perf_counter()
        try:
            with (directory / "run.log").open("w", encoding="utf-8") as log:
                log.write(dump_json(command, ensure_ascii=False) + "\n")
                log.flush()
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env, check=True)
            check_reports(directory, image, weights_hash)
            row["status"] = "complete"
        except Exception as exc:
            row["status"], row["error"] = "failed", str(exc)
        row["seconds"] = round(time.perf_counter() - started, 3)
        write_index(args.out_dir / "index.csv", rows)
        print(f"[{i}/{len(rows)}] {row['id']} {row['status']} ({row['seconds']} s)", flush=True)
    failed = sum(row["status"] != "complete" for row in rows)
    run.update(status="failed" if failed else "complete", completed=len(rows) - failed,
               failed=failed, finished_at=datetime.now(timezone.utc).isoformat())
    write_json(args.out_dir / "manifest.json", run)
    if failed:
        raise SystemExit(f"{failed} images failed; see index.csv and per-image run.log")
    print(f"Complete: {len(rows)} isolated reports in {args.out_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
