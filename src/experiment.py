"""Effective experiment configuration and its authorization fingerprint."""
import hashlib
import json
from pathlib import Path

from .imaging import ROOT


BASELINE = ROOT / "configs/baseline.yaml"
BASELINE_001 = ROOT / "outputs/phase55/baseline-001.yaml"
BASELINE_001_SHA256 = "a3d704d25da0db126cee96c15e98dd0156aa685863052050034185ef04734e5a"
BASELINE_001_SPLIT = "53b5bdfc6b2715e675bc2182cd0bfc4774db3257274be111c3fc68f7678a6960"
LEGACY_DEFAULTS = {
    "model": "MONAI 2D U-Net",
    "spatial_dims": 2,
    "in_channels": 1,
    "out_channels": 2,
    "num_res_units": 1,
    "norm": "INSTANCE",
    "activation": "PRELU",
    "optimizer": "AdamW",
    "weight_decay": 0.01,
    "loss": "DiceCE",
    "loss_options": {"to_onehot_y": True, "softmax": True, "include_background": False,
                     "lambda_dice": 1.0, "lambda_ce": 1.0},
    "selection_metric": "mean_case_foreground_dice",
    "prediction_threshold": 0.5,
    "sampling": "with_replacement",
}
PREPROCESSING = ("hu", "size", "slices_per_case", "positive_fraction", "rotation_deg",
                 "scale_delta", "intensity_delta", "noise", "ap_flip")


def effective_config(cfg):
    """Expand historically implicit values without changing old checkpoint behavior."""
    return {**LEGACY_DEFAULTS, "strides": [2] * (len(cfg["channels"]) - 1), **cfg}


def read_baseline():
    return effective_config(json.loads(BASELINE.read_text(encoding="utf-8")))


def config_text(cfg):
    return json.dumps(cfg, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)


def fingerprint(cfg):
    return hashlib.sha256(config_text(cfg).encode("utf-8")).hexdigest()


def differences(default, effective):
    return {key: (default.get(key), effective.get(key)) for key in sorted(default.keys() | effective.keys())
            if default.get(key) != effective.get(key)}


def check_snapshot(path: Path, approved_sha256):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != approved_sha256:
        raise ValueError("训练已中止：磁盘上的 config.yaml 与授权配置不一致")
    return json.loads(content)


def read_baseline_001():
    return check_snapshot(BASELINE_001, BASELINE_001_SHA256)


def validate_config(cfg):
    for key in ("model", "spatial_dims", "in_channels", "out_channels", "optimizer", "loss", "selection_metric"):
        if cfg[key] != LEGACY_DEFAULTS[key]:
            raise ValueError(f"不支持的配置 {key}={cfg[key]}")
    if cfg["sampling"] not in {"with_replacement", "unique_then_replacement"}:
        raise ValueError("未知抽样方式")
    if cfg["hu"][0] >= cfg["hu"][1] or not 0 <= cfg["positive_fraction"] <= 1:
        raise ValueError("HU 区间或阳性比例无效")
    if min(cfg[key] for key in ("size", "batch", "epochs", "patience", "slices_per_case", "lr")) <= 0:
        raise ValueError("尺寸、批大小、学习率、轮数、耐心值和采样量必须大于零")
    if not 0 < cfg["prediction_threshold"] < 1 or len(cfg["strides"]) != len(cfg["channels"]) - 1:
        raise ValueError("预测阈值或模型步幅无效")
