# 役割: 保存済み重みと入力パッチから基準SST・偏差・復元SSTを出力する。
"""前処理済み配列から基準SSTと偏差を用いてSSTを復元する。"""

from __future__ import annotations

# ── 使用するライブラリ・共通処理 ──────────────────
import argparse
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.models import AverageEstimationGenerator
from src.models.generator import build_anomaly_generator
from src.utils.config import load_config
from src.utils.checkpoint import load_generator_state
from src.utils.normalization import anomaly_to_sst_scale
from src.models.temporal_baseline import temporal_mean_nearest


REQUIRED_INPUT_KEYS = (
    "sst_volume",
    "mask_volume",
    "monthly_average",
    "monthly_mask",
)


# ── 処理に使用する関数・クラス ──────────────────
def resolve_device(requested_device: str) -> torch.device:  # 推論処理: CUDAが使えればGPU、無理ならCPUを返す
    if requested_device == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but unavailable; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(requested_device)


def _tensor_from_npz(archive: np.lib.npyio.NpzFile, key: str) -> torch.Tensor:  # 推論処理: npz内の指定キーをfloat32 Tensorに変換する
    assert key in archive, f"Input NPZ is missing required key {key!r}."
    return torch.as_tensor(np.asarray(archive[key]), dtype=torch.float32)


def _ensure_5d_volume(tensor: torch.Tensor, name: str) -> torch.Tensor:  # 推論処理: [B,1,T,H,W] になるよう次元を補う
    if tensor.ndim == 4:
        tensor = tensor.unsqueeze(0)
    assert tensor.ndim == 5, f"{name} must be [B, 1, T, H, W], got {tuple(tensor.shape)}"
    return tensor


def load_reconstruction_input(path: str | Path) -> dict[str, torch.Tensor]:  # 推論処理: 推論に必要なnpz入力をまとめて読む
    """推論入力を読み込む。

    入力は学習時と同じSST正規化を済ませ、欠損を0で埋めて有効マスクを付ける。
    生のフレームデータは直接受け付けない。出力pred_weekly/pred_sstは正規化SST、
    pred_anomalyは単位偏差であり、anomaly_rangeを掛けると℃になる。
    現在はNPZに対応する。他形式の追加にはデータローダーの変換方式を利用できる。"""
    path = Path(path)
    if path.suffix.lower() != ".npz":
        raise NotImplementedError("Inference currently supports .npz inputs only.")
    with np.load(path) as archive:
        arrays = {key: _tensor_from_npz(archive, key) for key in REQUIRED_INPUT_KEYS}
    return {key: _ensure_5d_volume(value, key) for key, value in arrays.items()}


def load_generator_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: str | Path,
    device: torch.device,
) -> None:  # 推論処理: 学習済み生成器のstate_dictをcheckpointから読む
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)
    load_generator_state(model, checkpoint)


def flow_input_hash(sst, mask):
    """フローの元入力を特定し、別サンプルとの取り違えを防ぐ。"""
    digest = hashlib.sha256()
    for value in (sst, mask):
        array = value.detach().cpu().float().numpy()
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def run_reconstruction(
    *,
    config: dict[str, Any],
    average_checkpoint: str | Path,
    anomaly_checkpoint: str | Path,
    input_path: str | Path,
    output_path: str | Path,
    device: torch.device,
) -> dict[str, np.ndarray]:  # 推論処理: 平均推定と異常補完を順に通してSSTを再構成する
    if config["data"].get("baseline_scope") == "full_domain":
        raise ValueError("Use src.infer.full_domain for full-domain baseline inference")
    inputs = {
        key: value.to(device)
        for key, value in load_reconstruction_input(input_path).items()
    }
    time_steps = int(config["data"]["time_steps"])
    average_generator = AverageEstimationGenerator(time_steps=time_steps).to(device)
    anomaly_generator = build_anomaly_generator(config, load_flow_weights=False).to(device)
    nearest = config["data"].get("baseline_method", "learned") == "temporal_mean_nearest"
    if not nearest:
        load_generator_checkpoint(average_generator, average_checkpoint, device)
    saved = torch.load(anomaly_checkpoint, map_location="cpu", weights_only=False)
    trained_method = saved.get("config", {}).get("data", {}).get("baseline_method", "learned")
    if trained_method != config["data"].get("baseline_method", "learned"):
        raise ValueError("Anomaly checkpoint baseline_method differs; retrain for the new baseline")
    load_generator_checkpoint(anomaly_generator, anomaly_checkpoint, device)
    average_generator.eval()
    anomaly_generator.eval()

    with torch.no_grad():
        diagnostics = temporal_mean_nearest(inputs["sst_volume"], inputs["mask_volume"]) if nearest else None
        pred_weekly = diagnostics["baseline"] if nearest else average_generator(
            inputs["sst_volume"],
            inputs["mask_volume"],
            inputs["monthly_average"],
            inputs["monthly_mask"],
        )
        flow_enabled = anomaly_generator.flow_features is not None
        result = anomaly_generator(
            inputs["sst_volume"], inputs["mask_volume"], pred_weekly.unsqueeze(2),
            **({'return_flow': True} if flow_enabled else {}),
        )
        pred_anomaly, flow = result if flow_enabled else (result, None)
        pred_sst = pred_weekly + pred_anomaly * anomaly_to_sst_scale(config["data"])

    output = {
        "pred_weekly": pred_weekly.detach().cpu().numpy(),
        "pred_anomaly": pred_anomaly.detach().cpu().numpy(),
        "pred_sst": pred_sst.detach().cpu().numpy(),
    }
    if flow is not None:
        scale = anomaly_generator.flow_config['flow_scale_pixels']
        output.update(flow_input_sha256=np.array(flow_input_hash(inputs["sst_volume"], inputs["mask_volume"])),
                      flow_pixels=flow[:,:2].cpu().numpy()*scale,
                      flow_valid_mask=flow[:,2:3].cpu().numpy(),
                      flow_direction=np.array('adjacent_forward_source_grid'),
                      flow_completion=np.array(anomaly_generator.flow_config['completion']),
                      flow_mask_semantics=np.array('finite_in_bounds_not_confidence' if anomaly_generator.flow_config['completion']=='dfc' else 'observed_support_not_confidence'),
                      flow_interval_hours=np.array(config['data'].get('time_interval_hours',6)))
    if nearest:
        output.update({key: value.cpu().numpy() for key, value in diagnostics.items()})
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **output)
    return output


def parse_args() -> argparse.Namespace:  # 推論処理: 入力・出力・checkpointのCLI引数を読む
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml.")
    parser.add_argument("--average-checkpoint")
    parser.add_argument("--anomaly-checkpoint", required=True)
    parser.add_argument("--input", required=True, help="Input .npz path.")
    parser.add_argument("--output", required=True, help="Output .npz path.")
    parser.add_argument("--device", default=None, help="Override config device.")
    return parser.parse_args()


def main() -> None:  # 推論処理: CLIから再構成を実行する入口
    args = parse_args()
    config = load_config(args.config)
    requested_device = args.device or str(config["training"]["device"])
    device = resolve_device(requested_device)
    run_reconstruction(
        config=config,
        average_checkpoint=args.average_checkpoint,
        anomaly_checkpoint=args.anomaly_checkpoint,
        input_path=args.input,
        output_path=args.output,
        device=device,
    )


# ── このファイルを直接実行した場合の入口 ────────────
if __name__ == "__main__":
    main()
