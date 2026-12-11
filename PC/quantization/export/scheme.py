"""量化格式、网络尺度约束及配置身份的公共定义。"""
import hashlib
from pathlib import Path
from schema import load_json


ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE = Path(__file__).with_name("configuration.json")
NO_PARAMS = [33, 34, 35, 38, 45]


def graph():
    """与 Dispatch 的 BUF 源及残差连接一致。"""
    src = {b: [b - 1] for b in range(1, 66)}
    src.update({3:[2],4:[2],5:[3],7:[6,4],9:[8],10:[8],11:[9],15:[14,10],
                17:[16],18:[16],19:[17],25:[24,18],27:[26],28:[26],29:[27],31:[30,28],
                36:[32,33,34,35],39:[38,25],40:[38,25],41:[39],43:[42,40],
                46:[45,15],47:[45,15],48:[46],50:[49,47],52:[51,44],53:[51,44],
                54:[52],56:[55,53],58:[57,37],59:[57,37],60:[58],62:[61,59],
                63:[50],64:[56],65:[62]})
    skip = {6:3,12:9,14:12,20:17,22:20,24:22,30:27}
    return src, skip


def validate_config(config, require_weights=True):
    if (config["version"] != 2 or config["acc_width"] != 40 or
            config["weight_granularity"] != "output_channel" or
            config["weight_zero_point"] != 0 or config["activation_zero_point"] != 0):
        raise ValueError("当前 RTL 只支持 v2、40 位累加、逐输出通道权重及零点 0")
    f = config["buf_frac"]
    if len(f) != 66 or any(type(x) is not int or not 0 <= x <= 7 for x in f):
        raise ValueError("buf_frac 必须包含 66 个 0..7 的整数")
    if f[0] != 7 or f[63:] != [2, 2, 2] or config["silu_in_frac"] != 14:
        raise ValueError("当前接口要求输入 F7、Detect F2 和 SiLU 输入 F14")
    if config["rounding"] != "nearest_even" or config["sigmoid_frac"] != 15:
        raise ValueError("当前 RTL 要求最近偶数舍入和 Sigmoid F15")
    if "weight_fractions" not in config:
        if require_weights:
            raise ValueError("配置缺少 weights.fraction_bits，请先运行 analysis/selection.py")
    else:
        fractions = config["weight_fractions"]
        if not isinstance(fractions, list) or len(fractions) != 66:
            raise ValueError("weights.fraction_bits 必须包含 BUF0..BUF65 共 66 个数组")
        for buf, values in enumerate(fractions):
            if not isinstance(values, list) or (not values) != (buf == 0 or buf in NO_PARAMS):
                raise ValueError(f"BUF{buf} 的权重小数位数组与算子类型不匹配")
            if any(type(x) is not int or not 0 <= x <= 15 for x in values):
                raise ValueError(f"BUF{buf} 的权重小数位必须为 0..15 的整数")
    src, skip = graph()
    for b, sources in src.items():
        if len({f[s] for s in sources}) != 1:
            raise ValueError(f"BUF{b} 的 Concat 源尺度不一致")
        if b in skip and f[b] != f[skip[b]]:
            raise ValueError(f"BUF{b} 的残差尺度不一致")
        if b in (33,34,35,38,45) and f[b] != f[sources[0]]:
            raise ValueError(f"BUF{b} 的池化/上采样尺度不一致")
    return config


def load_config(path=CONFIG_FILE, require_weights=True):
    return validate_config(load_json(Path(path).read_text(encoding="utf-8")), require_weights=require_weights)


def config_hash(path=CONFIG_FILE):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
