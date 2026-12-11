"""自维护产物的完整单词字段、元数据读写和纵向统计表。

内部统计表示保持不变，所有持久化字段在此转换为统一的公开命名。
schema_version 表示元数据结构；version 仍表示原有二进制参数格式。
"""
import csv
import json
from pathlib import Path
import re

SCHEMA_VERSION = 1
FILE_NAMES = {
    "params_pack8.bin": "parameters.bin", "param_map.mem": "addresses.mem",
    "buf_frac.mem": "fraction_bits.mem", "buf63.bin": "fine.bin",
    "buf64.bin": "medium.bin", "buf65.bin": "coarse.bin",
}
STAGES = {"pre_silu": "preactivation", "conv_input": "convolution_input",
          "concat_output": "concatenation_output"}
FIELDS = {
    "id": "identifier", "sha256": "digest", "buf": "buffer",
    "weights": "checkpoint", "weights_sha256": "checkpoint_digest",
    "config_sha256": "configuration_digest", "quant_config_sha256": "configuration_digest",
    "quant_config": "configuration", "acc_width": "accumulator_width",
    "weight_granularity": "weights.granularity", "weight_zero_point": "weights.zero_point",
    "weight_fractions": "weights.fraction_bits",
    "activation_zero_point": "features.zero_point", "buf_frac": "features.fraction_bits",
    "activation_clip_budget_pct": "features.clipping_percentage",
    "silu_in_frac": "activation.input.fraction_bits", "sigmoid_frac": "sigmoid.fraction_bits",
    "head_frac": "heads.fraction_bits", "calibration_manifest": "calibration.manifest",
    "calibration_weights_sha256": "calibration.checkpoint_digest",
    "ddr_base": "memory.start", "end_exclusive": "memory.end",
    "weight_bias_region_bytes": "parameter_region.bytes", "wfrac_bytes": "fractions.bytes",
    "param_map_bits": "address_bits", "dataset_manifest": "dataset.file",
    "dataset_manifest_sha256": "dataset.digest", "analysis_script_sha256": "script_digest",
    "candidate_fracs": "fraction_bits", "sample_size": "sampling.limit",
    "samples_per_image": "sampling.image_limit", "source_archive_sha256": "archive_digest",
    "source_url": "source_address", "copied_from": "source_file",
    "coco_image_id": "source.image_identifier", "annotated_class_ids": "categories",
    "input_frac": "input.fraction_bits", "input_sha256": "input_digest",
    "parameter_sha256": "parameter_digest", "ddr_regions": "regions",
    "pl_inference_us": "timing.hardware_microseconds", "ps_ip": "board_address",
    "transfer_and_inference_seconds": "timing.total_seconds",
    "buf1_bytes": "reference.bytes", "buf1_frac": "reference.fraction_bits",
    "buf1_acc_frac": "reference.accumulator.fraction_bits",
    "buf1_saturated": "reference.clipping.count", "buf1_values": "reference.clipping.total",
    "buf1_float_mae": "reference.errors.mean_absolute",
    "buf1_float_max_abs_error": "reference.errors.maximum_absolute",
    "buf1_sha256": "reference.digest", "dump_mismatches": "comparison.mismatches",
    "dump_first_mismatch": "comparison.first_difference",
    "buf1_reference_mae": "reference.errors.mean_absolute",
    "buf1_reference_saturated": "reference.clipping.count",
    "old_weight_bias_addresses_preserved": "addresses.preserved",
    "rounding_scalar_checks": "rounding.checks", "rtl_compile": "compilation",
    "weight_clipped": "weights.clipped_count",
    "candidate_buf_frac_matches_current": "comparison.fractions_equal",
    "candidate_manifest_path_valid": "comparison.manifest_valid",
    "elapsed_child_seconds": "elapsed_seconds", "identical_csv_reports": "comparison.reports_equal",
    "outputs_per_image": "output_count", "protected_files_unchanged": "files_preserved",
}
LAYER_FIELDS = {"buf":"buffer", "layer":"name", "weight_addr":"weights.address",
                "bias_addr":"biases.address", "wfrac_addr":"fractions.address",
                "in_frac":"input.fraction_bits", "out_frac":"output.fraction_bits",
                "cout":"output.channels", "padded_cout":"output.padded_channels",
                "weight_bytes":"weights.bytes"}
TABLE_FIELDS = {"buf":"buffer", "min":"minimum", "max":"maximum",
                "abs_max":"absolute_maximum", "std":"standard_deviation",
                "percentile_sample_count":"sample_count", "percentile_candidate_count":"candidate_count"}
IDENTITY = ("table", "buffer", "layer", "stage", "kind", "channel")


def document_kind(data):
    if isinstance(data, list):
        return "detections" if data and isinstance(data[0], dict) and "class_id" in data[0] else "list"
    for key, kind in (("acc_width","configuration"), ("param_map_bits","export"),
                      ("image_count","dataset"), ("dataset_manifest","batch"),
                      ("buf1_values","reference"), ("rounding_scalar_checks","validation"),
                      ("candidate_buf_frac_matches_current","verification"),
                      ("pl_inference_us","run"), ("original_wh","input"),
                      ("candidate_fracs","profile")):
        if key in data:
            return kind
    return "record"


def put(data, path, value):
    parts = path.split(".")
    for key in parts[:-1]:
        data = data.setdefault(key, {})
    data[parts[-1]] = value


def pop(data, path):
    parts = path.split(".")
    current = data
    for key in parts[:-1]:
        if not isinstance(current, dict) or key not in current:
            return False, None
        current = current[key]
    if not isinstance(current, dict) or parts[-1] not in current:
        return False, None
    value = current.pop(parts[-1])
    return True, value


def clean(data):
    result = {}
    for key, value in data.items():
        if isinstance(value, dict):
            value = clean(value)
            if not value:
                continue
        result[key] = value
    return result


def encode_document(data, kind=None):
    if isinstance(data, list):
        if all(isinstance(x, dict) for x in data):
            return [encode_document(x, "detection" if "class_id" in x else "record") for x in data]
        return data
    if not isinstance(data, dict):
        return data
    kind = kind or document_kind(data)
    result = {}
    mapping = LAYER_FIELDS if kind == "layer" else FIELDS
    for key, value in data.items():
        if key in ("schema_version", "document_type", "digest_algorithm"):
            continue
        if key == "quant_config":
            result["configuration"] = encode_document(value, "configuration")
        elif key == "layers":
            result[key] = [encode_document(x, "layer") for x in value]
        elif key in ("files", "outputs") and isinstance(value, dict):
            field = "digest" if key == "files" else "bytes"
            result[key] = [{"name": FILE_NAMES.get(name, name), field: item} for name, item in value.items()]
        elif key == "original_wh":
            result["original"] = dict(zip(("width", "height"), value))
        elif key == "pad_left_top":
            result["padding"] = dict(zip(("left", "top"), value))
        elif key in ("buf1_acc_min_max", "buf1_acc_q14_min_max"):
            target = "accumulator" if key == "buf1_acc_min_max" else "normalized"
            put(result, "reference." + target + ".minimum", value[0])
            put(result, "reference." + target + ".maximum", value[1])
        elif key == "class_id":
            result["category_index"] = value
        elif key == "xyxy":
            result["bounds"] = dict(zip(("left", "top", "right", "bottom"), value))
        elif key == "regions":
            result[key] = value
        elif key == "ddr_regions":
            result["regions"] = [{"name": x["name"], "start": x["start"], "end": x["end_exclusive"]} for x in value]
        else:
            put(result, mapping.get(key, key), encode_document(value) if isinstance(value, (dict, list)) else value)
    if kind not in ("record", "layer", "detection"):
        result["schema_version"] = SCHEMA_VERSION
        result["document_type"] = kind
        result["digest_algorithm"] = "sha256"
    return result


def decode_document(data, kind=None):
    if isinstance(data, list):
        return [decode_document(x, "detection" if isinstance(x, dict) and "category_index" in x else "record")
                if isinstance(x, dict) else x for x in data]
    if not isinstance(data, dict):
        return data
    if "schema_version" in data and data["schema_version"] != SCHEMA_VERSION:
        raise ValueError("不支持的产物字段结构")
    kind = kind or data.get("document_type", "record")
    current = json.loads(json.dumps(data))
    for key in ("schema_version", "document_type", "digest_algorithm"):
        current.pop(key, None)
    result = {}
    mapping = LAYER_FIELDS if kind == "layer" else FIELDS
    # 这些字段在不同文档中共享公开名称，但内部表示不同。
    allowed = dict(mapping)
    if kind in ("reference", "input", "run"):
        allowed.pop("config_sha256", None)
    else:
        allowed.pop("quant_config_sha256", None)
    if kind == "validation":
        allowed.pop("buf1_float_mae", None)
        allowed.pop("buf1_saturated", None)
    else:
        allowed.pop("buf1_reference_mae", None)
        allowed.pop("buf1_reference_saturated", None)
    for old, new in allowed.items():
        if old in ("quant_config", "ddr_regions"):
            continue
        found, value = pop(current, new)
        if found:
            result[old] = value
    if "configuration" in current:
        result["quant_config"] = decode_document(current.pop("configuration"), "configuration")
    if "layers" in current:
        result["layers"] = [decode_document(x, "layer") for x in current.pop("layers")]
    for key in ("files", "outputs"):
        if isinstance(current.get(key), list):
            field = "digest" if key == "files" else "bytes"
            result[key] = {x["name"]: x[field] for x in current.pop(key)}
    if "original" in current:
        v = current.pop("original"); result["original_wh"] = [v["width"], v["height"]]
    if "padding" in current:
        v = current.pop("padding"); result["pad_left_top"] = [v["left"], v["top"]]
    for name, old in (("accumulator", "buf1_acc_min_max"), ("normalized", "buf1_acc_q14_min_max")):
        found, low = pop(current, "reference." + name + ".minimum")
        if found:
            _, high = pop(current, "reference." + name + ".maximum")
            result[old] = [low, high]
    if "regions" in current:
        result["ddr_regions"] = [{"name":x["name"], "start":x["start"], "end_exclusive":x["end"]} for x in current.pop("regions")]
    if kind == "detection":
        result["class_id"] = current.pop("category_index")
        v = current.pop("bounds");result["xyxy"] = [v[x] for x in ("left", "top", "right", "bottom")]
    for key, value in clean(current).items():
        result[key] = decode_document(value) if isinstance(value, (dict, list)) else value
    return result


def dump_json(data, *args, **kwargs):
    return json.dumps(encode_document(data), *args, **kwargs)


def load_json(text, *args, **kwargs):
    return decode_document(json.loads(text, *args, **kwargs))


def write_csv(path, rows, fields=None):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_statistics(directory, features, weights, channels):
    """将候选格式与分位数纵向保存，不改变任何统计数值。"""
    directory = Path(directory)
    clipping, percentiles = [], []
    for table, rows in (("features", features), ("parameters", weights), ("weight_channels", channels)):
        basic = []
        for row in rows:
            item = {TABLE_FIELDS.get(k,k): STAGES.get(v,v) if k == "stage" else v for k,v in row.items()
                    if not k.startswith("abs_p") and not re.fullmatch(r"f-?\d+_(clipped|clip_pct)", k)
                    and k not in ("legacy_clipped", "legacy_clip_pct")}
            basic.append(item)
            identity = {key:item.get(key, "") for key in IDENTITY};identity["table"] = table
            for key, value in row.items():
                match = re.fullmatch(r"f(-?\d+)_clipped", key)
                if match:
                    fraction = int(match[1])
                    clipping.append({**identity, "bit_width":8, "fraction_bits":fraction,
                                     "clipped_count":value, "total_count":row["count"],
                                     "percentage":row[f"f{fraction}_clip_pct"]})
                match = re.fullmatch(r"abs_p([\d.]+)(_approx)?", key)
                if match:
                    percentiles.append({**identity, "percentile":match[1], "absolute_value":value,
                                        "sample_count":row.get("percentile_sample_count",row["count"]),
                                        "candidate_count":row.get("percentile_candidate_count",row["count"]),
                                        "approximate":bool(match[2])})
            if "legacy_clipped" in row:
                bias = row["kind"] == "bias"
                clipping.append({**identity,"bit_width":32 if bias else 8,"fraction_bits":14 if bias else 7,
                                 "clipped_count":row["legacy_clipped"], "total_count":row["count"],
                                 "percentage":row["legacy_clip_pct"]})
        write_csv(directory / (table + ".csv"), basic)
    write_csv(directory / "clipping.csv",clipping)
    write_csv(directory / "percentiles.csv",percentiles)


def read_statistics(directory, table="features"):
    """将公开纵向表读回计算使用的内部表示。"""
    directory = Path(directory)
    reverse = {v:k for k,v in TABLE_FIELDS.items()}
    stage_reverse = {v:k for k,v in STAGES.items()}
    rows = read_csv(directory / (table + ".csv"))
    def identity(row):
        return tuple(str(row.get(k,"")) for k in IDENTITY[1:])
    lookup = {identity(row):row for row in rows}
    for row in read_csv(directory / "clipping.csv"):
        if row["table"] != table:continue
        target = lookup[identity(row)]
        if table == "features":
            target[f"f{row['fraction_bits']}_clipped"] = row["clipped_count"]
            target[f"f{row['fraction_bits']}_clip_pct"] = row["percentage"]
        else:
            target["legacy_clipped"] = row["clipped_count"]
            target["legacy_clip_pct"] = row["percentage"]
    for row in read_csv(directory / "percentiles.csv"):
        if row["table"] != table:continue
        approximate = str(row["approximate"]).lower() == "true"
        lookup[identity(row)][f"abs_p{row['percentile']}" + ("_approx" if approximate else "")] = row["absolute_value"]
    return [{reverse.get(k,k):stage_reverse.get(v,v) if k == "stage" else v for k,v in row.items()} for row in rows]


def write_index_rows(path, rows):
    write_csv(path,[{"identifier":x["id"], "image":x["image"], "report_directory":x["reports"],
                     "status":x["status"], "seconds":x["seconds"], "error":x["error"]} for x in rows])
