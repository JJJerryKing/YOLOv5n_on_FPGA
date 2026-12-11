"""当前 YOLOv5n 的 640x640、INT8、PACK=8 输入预处理。"""
import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parent / "quantization/export"))
from scheme import config_hash, load_config, validate_config


def prepare_input(image_path: Path, config=None, config_id=None):
    """@brief 执行 640x640 letterbox、输入量化和 PACK=8 通道打包。"""
    config = load_config() if config is None else validate_config(config)
    config_id = config_hash() if config_id is None else config_id
    bgr = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"无法读取图片：{image_path}")
    height, width = bgr.shape[:2]
    ratio = min(640 / height, 640 / width)
    new_w, new_h = round(width * ratio), round(height * ratio)
    dw, dh = (640 - new_w) / 2, (640 - new_h) / 2
    left, top = round(dw - 0.1), round(dh - 0.1)
    resized = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    letterbox = cv2.copyMakeBorder(
        resized, top, round(dh + 0.1), left, round(dw + 0.1),
        cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    rgb = letterbox[:, :, ::-1]
    quantized = np.clip(np.rint(rgb.astype(np.float64) * (2.0 ** config["buf_frac"][0] / 255)),
                        -128, 127).astype(np.int8)
    packed = np.zeros((640, 640, 8), dtype=np.int8)
    packed[:, :, :3] = quantized
    payload = packed.tobytes()
    info = {
        "image": str(image_path.resolve()),
        "quant_config_sha256": config_id,
        "input_frac": config["buf_frac"][0],
        "original_wh": [width, height],
        "ratio": ratio,
        "pad_left_top": [left, top],
        "input_bytes": len(payload),
        "input_sha256": hashlib.sha256(payload).hexdigest(),
    }
    return payload, info, letterbox


def save_png(path: Path, image):
    """@brief 使用支持中文文件路径的方式保存 PNG。"""
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError(f"无法编码图片：{path}")
    path.write_bytes(encoded.tobytes())
