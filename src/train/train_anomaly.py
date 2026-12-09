# 役割: 基準SSTに対する偏差生成器と識別器を学習し、損失ログと重みを保存する。
"""ひまわりデータまたは合成データでアノマリー補完ネットワークを学習する。"""

from __future__ import annotations

# ── 使用するライブラリ・共通処理 ──────────────────
import argparse
import math
import random
import time
from collections.abc import Mapping
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.losses import (
    discriminator_loss,
    generator_adversarial_loss,
    masked_mse_loss,
)
from src.losses import reconstruction_loss, loss_weights
from src.models.discriminator import build_discriminator
from src.datasets.unified_dataset import create_training_loader
from src.models import AnomalyInpaintingGenerator, AverageEstimationGenerator, Discriminator
from src.models.generator import build_anomaly_generator
from src.utils.config import load_config
from src.utils.checkpoint import MODEL_FORMAT, load_generator_state
from src.utils.normalization import anomaly_to_sst_scale
from src.models.temporal_baseline import temporal_mean_nearest


# ── 処理に使用する関数・クラス ──────────────────
class SyntheticAnomalyDataset(Dataset[dict[str, torch.Tensor]]):  # 学習処理: 形状確認用の異常補完サンプルを乱数で作る
    """アノマリー学習バッチと同じ形状の乱数テンソルを作る。"""

    def __init__(
        self,
        *,
        num_samples: int,
        time_steps: int,
        patch_size: int,
        observed_probability: float = 0.8,
    ) -> None:
        super().__init__()
        assert num_samples > 0, f"num_samples must be positive, got {num_samples}"
        assert time_steps > 0, f"time_steps must be positive, got {time_steps}"
        assert patch_size > 0, f"patch_size must be positive, got {patch_size}"
        assert 0.0 < observed_probability <= 1.0, (
            "observed_probability must be in (0, 1], "
            f"got {observed_probability}"
        )
        self.num_samples = num_samples
        self.time_steps = time_steps
        self.patch_size = patch_size
        self.observed_probability = observed_probability

    def __len__(self) -> int:
        return self.num_samples

    def _mask(self, *shape: int) -> torch.Tensor:
        return (torch.rand(*shape) < self.observed_probability).float()

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        del idx
        height = width = self.patch_size
        time_steps = self.time_steps

        weekly_average = torch.rand(1, height, width) * 2.0 - 1.0
        target_anomaly = 0.25 * torch.randn(1, height, width)
        target_sst = (weekly_average + target_anomaly).clamp(-1.0, 1.0)

        temporal_noise = 0.1 * torch.randn(1, time_steps, height, width)
        sst_volume = target_sst.unsqueeze(1).repeat(1, time_steps, 1, 1)
        sst_volume = (sst_volume + temporal_noise).clamp(-1.0, 1.0)

        mask_volume = self._mask(1, time_steps, height, width)
        target_mask = self._mask(1, height, width)
        assimilation_sst = (target_sst + 0.02 * torch.randn_like(target_sst)).clamp(
            -1.0,
            1.0,
        )

        return {
            "sst_volume": sst_volume,
            "mask_volume": mask_volume,
            "target_sst": target_sst,
            "target_mask": target_mask,
            "random_cloud_mask": self._mask(1, height, width),
            "weekly_average": weekly_average,
            "monthly_average": weekly_average.unsqueeze(1).clone(),
            "monthly_mask": torch.ones_like(weekly_average).unsqueeze(1),
            "assimilation_sst": assimilation_sst,
        }


def set_seed(seed: int) -> None:  # 学習処理: 再現性のためPython/NumPy/PyTorchの乱数を固定する
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested_device: str) -> torch.device:  # 学習処理: CUDA可否を見て実際に使うdeviceを決める
    if requested_device == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but unavailable; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(requested_device)


def move_batch_to_device(
    batch: Mapping[str, torch.Tensor],
    device: torch.device,
) -> dict[str, torch.Tensor]:  # 学習処理: DataLoaderから来たバッチをdeviceへ移す
    return {key: value.to(device) for key, value in batch.items()}


def set_requires_grad(module: nn.Module, requires_grad: bool) -> None:  # 学習処理: Dの勾配を止める/戻す
    for parameter in module.parameters():
        parameter.requires_grad_(requires_grad)


def create_synthetic_anomaly_loader(
    config: Mapping[str, Any],
    *,
    num_samples: int,
) -> DataLoader[dict[str, torch.Tensor]]:  # 学習処理: 異常補完用の疑似バッチをDataLoader化する
    data_config = config["data"]
    training_config = config["training"]
    dataset = SyntheticAnomalyDataset(
        num_samples=num_samples,
        time_steps=int(data_config["time_steps"]),
        patch_size=int(data_config["patch_size"]),
    )
    return DataLoader(
        dataset,
        batch_size=int(training_config["batch_size"]),
        shuffle=True,
        num_workers=int(training_config.get("num_workers", 0)),
        pin_memory=bool(training_config.get("device") == "cuda" and torch.cuda.is_available()),
    )


def build_anomaly_training_components(
    config: Mapping[str, Any],
    device: torch.device,
) -> tuple[  # 学習処理: 生成器・識別器・各最適化器を初期化する
    AnomalyInpaintingGenerator,
    Discriminator,
    torch.optim.Optimizer,
    torch.optim.Optimizer,
]:
    optimizer_config = config["optimizer"]
    generator = build_anomaly_generator(config).to(device)
    discriminator = build_discriminator(config["loss"]).to(device)
    optimizer_g = torch.optim.Adam(
        (p for p in generator.parameters() if p.requires_grad),
        lr=float(optimizer_config["lr_generator"]),
        betas=(float(optimizer_config["beta1"]), float(optimizer_config["beta2"])),
    )
    optimizer_d = torch.optim.Adam(
        discriminator.parameters(),
        lr=float(optimizer_config["lr_discriminator"]),
        betas=(float(optimizer_config["beta1"]), float(optimizer_config["beta2"])),
    )
    return generator, discriminator, optimizer_g, optimizer_d


def load_frozen_average_generator(checkpoint_path, config, device):
    """正規化情報を確認し、旧方式の第1段階の平均推定器を一度だけ読み込む。"""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if "config" in checkpoint:
        saved = checkpoint["config"]["data"]
        for key in ("time_steps", "min_temp", "max_temp", "time_interval_hours", "satellite"):
            if key in saved and key in config["data"] and saved[key] != config["data"][key]:
                raise ValueError(f"Average checkpoint data.{key} differs from training config")
    model = AverageEstimationGenerator(time_steps=int(config["data"]["time_steps"])).to(device)
    load_generator_state(model, checkpoint)
    model.requires_grad_(False)
    model.eval()
    return model


def apply_random_cloud_mask(batch):
    """式(9)：入力だけを変更し、式(7)用の教師値とマスクは保持する。

    random_cloud_maskは別画像の晴天マスク（1＝保持）。同じ空間パターンを
    全入力時刻に適用し、隠した対象を別時刻の同位置からコピーできないようにする。
    これは旧方式の追加遮蔽であり、現行の自然マスク方式では呼び出さない。"""
    sst, valid = batch['sst_volume'], batch['mask_volume']
    if 'random_cloud_mask' not in batch:
        raise ValueError('Anomaly training requires random_cloud_mask from another training image')
    keep = batch['random_cloud_mask']
    if keep.shape != sst[:, :, -1].shape or not torch.all((keep == 0) | (keep == 1)):
        raise ValueError('random_cloud_mask must be binary [B,1,H,W], 1=keep')
    combined = valid * keep.unsqueeze(2)
    return torch.where(combined > 0, sst, 0.0), combined


def train_one_epoch(
    *,
    generator: AnomalyInpaintingGenerator,
    discriminator: Discriminator,
    loader: DataLoader[dict[str, torch.Tensor]],
    optimizer_g: torch.optim.Optimizer,
    optimizer_d: torch.optim.Optimizer,
    config: Mapping[str, Any],
    device: torch.device,
    max_batches: int | None = None,
    average_generator: AverageEstimationGenerator | None = None,
) -> dict[str, float]:  # 学習処理: 生成器と識別器を交互に1エポック更新する
    # 生成器と識別器を学習モードにする。旧平均推定器を使う場合はその重みを固定する。
    generator.train()
    discriminator.train()
    if average_generator is not None:
        average_generator.requires_grad_(False)
        average_generator.eval()

    loss_config = config["loss"]
    # 設定から再構成損失と敵対的損失の重みを取得する。
    lambda_rec, lambda_adv = loss_weights(loss_config, "ano")
    beta = float(loss_config.get("physical_beta", 0.5))
    rec_loss = lambda p, t, m: reconstruction_loss(p, t, m, loss_config)
    data_config = config["data"]
    anomaly_scale = anomaly_to_sst_scale(data_config)
    use_amp = bool(config["training"].get("mixed_precision", False)) and device.type == "cuda"

    def autocast_context():
        return torch.cuda.amp.autocast(enabled=True) if use_amp else nullcontext()

    total_d = 0.0
    total_g = 0.0
    total_rec = 0.0
    total_adv = 0.0
    steps = 0
    log_interval = int(config["training"].get("baseline_log_interval", 100))
    if log_interval < 0:
        raise ValueError("baseline_log_interval must be nonnegative")

    for batch_index, raw_batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break

        # データローダーが作った1バッチを、指定されたCPUまたはGPUへ移す。
        batch = move_batch_to_device(raw_batch, device)
        if data_config.get("baseline_method", "learned") == "temporal_mean_nearest":
            # 9時刻それぞれの観測マスクを保持し、追加遮蔽しない。
            masked_sst, masked_valid = batch["sst_volume"], batch["mask_volume"]
        else:
            masked_sst, masked_valid = apply_random_cloud_mask(batch)
        if data_config.get("baseline_method", "learned") == "temporal_mean_nearest":
            if data_config.get("baseline_scope", "patch") == "full_domain":
                if "temporal_baseline" not in batch:
                    raise ValueError("Full-domain baseline must be supplied by unified loader")
                weekly_average = batch["temporal_baseline"]
            else:
                show = log_interval > 0 and (batch_index == 0 or (batch_index + 1) % log_interval == 0)
                total_batches = min(len(loader), max_batches) if max_batches is not None else len(loader)
                prefix = f"[基準SST batch={batch_index+1}/{total_batches}]" if show else None
                # 現方式の基準画像：9時刻の観測平均を作り、残る欠損を最近傍補間する。
                weekly_average = temporal_mean_nearest(masked_sst, masked_valid, log_prefix=prefix)["baseline"]
        elif average_generator is None:
            # 独立した合成テスト用の分岐。旧方式での実データ実行には第1段階の平均推定器が必要。
            weekly_average = batch["weekly_average"]
        else:
            with torch.no_grad(), autocast_context():
                weekly_average = average_generator(
                    batch["sst_volume"], batch["mask_volume"],
                    batch["monthly_average"], batch["monthly_mask"],
                )
            weekly_average = weekly_average.detach()
        # 変数名はweekly_averageだが、現方式では9時刻平均＋補間で作った短期基準SSTを表す。
        weekly_average_5d = weekly_average.unsqueeze(2)
        target_sst = batch["target_sst"]
        target_mask = batch["target_mask"]
        show_flow = generator.flow_features is not None and log_interval > 0 and (batch_index == 0 or (batch_index+1)%log_interval == 0)
        if show_flow:
            print(f'[RAFT batch={batch_index+1}] フロー特徴（設定時はDFC補完を含む）＋生成器の順伝播開始', flush=True)
            started_flow = time.perf_counter()
        with autocast_context():
            pred_anomaly = generator(
                masked_sst,
                masked_valid,
                weekly_average_5d,
            )
            # 予測偏差をSSTと同じ正規化尺度へ戻し、基準SSTに足して復元する。
            pred_sst = weekly_average + pred_anomaly * anomaly_scale
        if show_flow:
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            print(f'[RAFT batch={batch_index+1}] 順伝播完了: {time.perf_counter()-started_flow:.3f}s', flush=True)
        use_adversarial = "assimilation_sst" in batch and lambda_adv > 0.0
        if use_adversarial:
            # 識別器の更新：実データ同化SSTと生成SSTを識別する。detachで生成器への逆伝播を止める。
            optimizer_d.zero_grad(set_to_none=True)
            with autocast_context():
                real_logits = discriminator(batch["assimilation_sst"])
                fake_logits = discriminator(pred_sst.detach())
                loss_d = (lambda_adv if "physical_alpha" in loss_config else 1.0) * discriminator_loss(real_logits, fake_logits, beta)
            loss_d.backward()
            optimizer_d.step()
        else:
            loss_d = pred_sst.new_zeros(())

        if use_adversarial:
            # 生成器の更新中は識別器の重みを固定するが、識別結果から生成器への勾配は流す。
            set_requires_grad(discriminator, False)
        optimizer_g.zero_grad(set_to_none=True)
        with autocast_context():
            # 観測できた対象時刻の画素だけで、復元SSTの再構成誤差を計算する。
            loss_rec = rec_loss(pred_sst, target_sst, target_mask)
            if use_adversarial:
                fake_logits_for_g = discriminator(pred_sst)
                loss_adv = generator_adversarial_loss(fake_logits_for_g, beta)
            else:
                loss_adv = pred_sst.new_zeros(())
            # 再構成誤差と敵対的損失を重み付きで合計し、生成器を更新する。
            loss_g = lambda_rec * loss_rec + lambda_adv * loss_adv
        loss_g.backward()
        optimizer_g.step()
        if use_adversarial:
            set_requires_grad(discriminator, True)

        # バッチごとの損失を蓄積し、エポック終了時に平均値としてログへ渡す。
        total_d += float(loss_d.detach().cpu())
        total_g += float(loss_g.detach().cpu())
        total_rec += float(loss_rec.detach().cpu())
        total_adv += float(loss_adv.detach().cpu())
        steps += 1

    assert steps > 0, "No training batches were processed."
    return {
        "loss_d": total_d / steps,
        "loss_g": total_g / steps,
        "loss_rec": total_rec / steps,
        "loss_adv": total_adv / steps,
    }


def save_checkpoint(
    *,
    path: Path,
    epoch: int,
    generator: nn.Module,
    discriminator: nn.Module,
    optimizer_g: torch.optim.Optimizer,
    optimizer_d: torch.optim.Optimizer,
    config: Mapping[str, Any],
) -> None:  # 学習処理: epochやoptimizer状態をcheckpointに保存する
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_format": MODEL_FORMAT,
            "epoch": epoch,
            "generator_state_dict": generator.state_dict(),
            "discriminator_state_dict": discriminator.state_dict(),
            "adversarial_objective": "physical_model_minimax_global_local" if config["loss"].get("discriminator") == "global_local" else "hirahara_eq2_minimax",
            "optimizer_g_state_dict": optimizer_g.state_dict(),
            "optimizer_d_state_dict": optimizer_d.state_dict(),
            "config": dict(config),
        },
        path,
    )


def parse_args() -> argparse.Namespace:  # 学習処理: configやsynthetic指定のCLI引数を読む
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml.")
    parser.add_argument(
        "--average-checkpoint",
        default=None,
        help="Frozen average-generator checkpoint; required for real-data training.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use synthetic random tensors instead of preprocessed Himawari NPZ files.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        help="Unified pipeline output directory (legacy Himawari products also supported).",
    )
    parser.add_argument(
        "--synthetic-num-samples",
        type=int,
        default=None,
        help="Number of synthetic samples. Defaults to one epoch-sized batch set.",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Optional debug limit on batches per epoch.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override config epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override config batch size.")
    parser.add_argument("--device", default=None, help="Override config device.")
    parser.add_argument(
        "--checkpoint-dir",
        default=None,
        help="Override config checkpoint directory.",
    )
    return parser.parse_args()


def apply_cli_overrides(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:  # 学習処理: CLIで学習設定を上書きする
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        config["training"]["batch_size"] = args.batch_size
    if args.device is not None:
        config["training"]["device"] = args.device
    if args.checkpoint_dir is not None:
        config["paths"]["checkpoint_dir"] = args.checkpoint_dir
    return config


def main() -> None:  # 学習処理: 実データまたはsyntheticで異常補完を学習する入口
    args = parse_args()
    if args.synthetic and args.data_root is not None:
        raise ValueError("Choose either --synthetic or --data-root, not both.")
    if not args.synthetic and args.data_root is None:
        raise ValueError("Real-data training requires --data-root.")

    config = apply_cli_overrides(load_config(args.config), args)
    from src.models.raft_features import validate_flow_config, validate_chairs_file, checkpoint_path
    flow = validate_flow_config(config)
    if flow['enabled']:
        validate_chairs_file(checkpoint_path(flow))
        if flow['completion'] == 'dfc':
            print('DFC: 既存重み固定 / 往復フロー補完 / 補完後dx・dyと範囲内マスクをGANへ結合', flush=True)
        print(f"RAFT: FlyingChairsのみ・固定重み / フロー補完={flow['completion']} / 追加特徴を結合して5→1チャネル", flush=True)
    nearest = config["data"].get("baseline_method", "learned") == "temporal_mean_nearest"
    if not nearest and not args.synthetic and args.average_checkpoint is None:
        raise ValueError("Real-data anomaly training requires --average-checkpoint.")
    config = apply_cli_overrides(load_config(args.config), args)
    config["training"]["average_checkpoint"] = (
        str(Path(args.average_checkpoint).resolve()) if args.average_checkpoint else None
    )
    set_seed(int(config.get("seed", 42)))
    device = resolve_device(str(config["training"]["device"]))
    average_generator = (
        load_frozen_average_generator(args.average_checkpoint, config, device)
        if args.average_checkpoint and not nearest else None
    )
    print("Baseline: nine-frame mean + nearest fill" if nearest else "Weekly baseline: frozen average generator" if average_generator is not None
          else "Weekly baseline: synthetic observed average (isolated debug mode)")
    batch_size = int(config["training"]["batch_size"])
    epochs = int(config["training"]["epochs"])
    if args.synthetic:
        synthetic_num_samples = args.synthetic_num_samples or batch_size * 2
        loader = create_synthetic_anomaly_loader(
            config,
            num_samples=synthetic_num_samples,
        )
    else:
        assert args.data_root is not None
        loader = create_training_loader(args.data_root, config, stage="anomaly")
        if loader.dataset.selection_counts:
            print(f"Sample selection: {loader.dataset.selection_counts}")
        print(
            f"Loaded {len(loader.dataset)} samples from {args.data_root}. "
            + ("Data-assimilation adversarial inputs are enabled." if hasattr(loader.dataset, "pool")
             else "Data-assimilation fields are absent, so adversarial loss is disabled.")
        )
    generator, discriminator, optimizer_g, optimizer_d = build_anomaly_training_components(
        config,
        device,
    )

    checkpoint_dir = Path(config["paths"]["checkpoint_dir"]) / "anomaly"
    for epoch_index in range(epochs):
        metrics = train_one_epoch(
            generator=generator,
            discriminator=discriminator,
            loader=loader,
            optimizer_g=optimizer_g,
            optimizer_d=optimizer_d,
            config=config,
            device=device,
            max_batches=args.max_batches,
            average_generator=average_generator,
        )
        if not all(math.isfinite(value) for value in metrics.values()):
            raise FloatingPointError(f"Nonfinite training metrics: {metrics}")
        epoch = epoch_index + 1
        print(
            f"epoch={epoch}/{epochs} "
            f"loss_d={metrics['loss_d']:.6f} "
            f"loss_g={metrics['loss_g']:.6f} "
            f"loss_rec={metrics['loss_rec']:.6f} "
            f"loss_adv={metrics['loss_adv']:.6f}"
        )
        save_checkpoint(
            path=checkpoint_dir / "latest.pth",
            epoch=epoch,
            generator=generator,
            discriminator=discriminator,
            optimizer_g=optimizer_g,
            optimizer_d=optimizer_d,
            config=config,
        )


# ── このファイルを直接実行した場合の入口 ────────────
if __name__ == "__main__":
    main()
