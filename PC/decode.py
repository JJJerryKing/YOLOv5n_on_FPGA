"""按当前三路 INT8/PACK=8 logits 生成类别、置信度及原图坐标。"""
import argparse
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "quantization/export"))
from schema import dump_json, load_json


import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, help="输入报告，默认读取 <dump-dir>/input.json")
    parser.add_argument("--out", type=Path, help="检测结果，默认写入 <dump-dir>/detections.json")
    parser.add_argument("--quant-manifest", type=Path, default=ROOT / "quantization/export/artifacts/manifest.json")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    args = parser.parse_args()
    args.report = args.report or args.dump_dir / "input.json"
    args.out = args.out or args.dump_dir / "detections.json"
    info = load_json(args.report.read_text(encoding="utf-8"))
    quant = load_json(args.quant_manifest.read_text(encoding="utf-8"))
    if info.get("quant_config_sha256") != quant["config_sha256"]:
        raise ValueError("输入报告缺少匹配的量化配置身份，不能推断旧 logits 的尺度")
    buf_frac = quant["quant_config"]["buf_frac"]
    anchors = (
        ((10, 13), (16, 30), (33, 23)),
        ((30, 61), (62, 45), (59, 119)),
        ((116, 90), (156, 198), (373, 326)),
    )
    boxes, scores, classes = [], [], []
    for buf, size, stride, head_anchors in zip((63, 64, 65), (80, 40, 20), (8, 16, 32), anchors):
        raw = np.fromfile(args.dump_dir / {63: "fine.bin", 64: "medium.bin", 65: "coarse.bin"}[buf], dtype=np.int8)
        if raw.size != 256 * size * size:
            raise ValueError(f"BUF{buf} 字节数错误 {raw.size}")
        # [group,y,x,lane] -> [anchor,y,x,85]，去掉第 256 个填充通道。
        logits = raw.reshape(32, size, size, 8).transpose(0, 3, 1, 2).reshape(256, size, size)[:255]
        logits = logits.reshape(3, 85, size, size).transpose(0, 2, 3, 1).astype(np.float64) / (2.0 ** buf_frac[buf])
        prob = 1 / (1 + np.exp(-logits))
        cls = np.argmax(prob[..., 5:], axis=-1)
        score = prob[..., 4] * np.max(prob[..., 5:], axis=-1)
        a, y, x = np.where(score >= args.conf)
        if a.size == 0:
            continue
        xy = (prob[a, y, x, :2] * 2 - 0.5 + np.stack((x, y), axis=1)) * stride
        wh = (prob[a, y, x, 2:4] * 2) ** 2 * np.asarray(head_anchors)[a]
        boxes.append(np.concatenate((xy - wh / 2, xy + wh / 2), axis=1))
        scores.append(score[a, y, x])
        classes.append(cls[a, y, x])

    detections = []
    if boxes:
        boxes = np.concatenate(boxes)
        scores = np.concatenate(scores)
        classes = np.concatenate(classes)
        order = np.argsort(-scores, kind="stable")
        while order.size and len(detections) < 300:
            i = order[0]
            box = boxes[i].copy()
            box[[0, 2]] = (box[[0, 2]] - info["pad_left_top"][0]) / info["ratio"]
            box[[1, 3]] = (box[[1, 3]] - info["pad_left_top"][1]) / info["ratio"]
            box[[0, 2]] = np.clip(box[[0, 2]], 0, info["original_wh"][0])
            box[[1, 3]] = np.clip(box[[1, 3]], 0, info["original_wh"][1])
            detections.append({"class_id": int(classes[i]), "confidence": float(scores[i]),
                               "xyxy": box.tolist()})
            rest = order[1:]
            inter_wh = np.maximum(0, np.minimum(boxes[i, 2:], boxes[rest, 2:]) -
                                  np.maximum(boxes[i, :2], boxes[rest, :2]))
            inter = inter_wh.prod(axis=1)
            union = ((boxes[i, 2:] - boxes[i, :2]).prod() +
                     (boxes[rest, 2:] - boxes[rest, :2]).prod(axis=1) - inter)
            iou = inter / np.maximum(union, 1e-12)
            order = rest[(classes[rest] != classes[i]) | (iou <= args.iou)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dump_json(detections, indent=2), encoding="utf-8")
    print(f"{len(detections)} detections written to {args.out}")


if __name__ == "__main__":
    main()
