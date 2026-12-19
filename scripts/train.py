"""模型训练入口脚本。

使用方法:
    python3 scripts/train.py --config configs/default.yaml
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import math
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, RandomSampler, WeightedRandomSampler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import (
    ExperimentalAugment,
    PXRDDataset,
    build_augment_from_config,
    class_counts_for_rows,
    fixed_perturbed_validation,
    labels_for_rows,
    load_splits,
)
from src.models import (
    BiGRUPatchClassifier,
    ConvNeXt1D,
    DualPlaneMambaClassifier,
    PatchTSTClassifier,
    ResNet1D,
    XRDCTMClassifier,
)
from src.training import (
    build_loss_from_config,
    configure_backend,
    evaluate,
    rare_classes_from_counts,
    supervised_contrastive_config,
    train_one_epoch,
)
from src.utils import atomic_torch_save, capture_rng_state, load_config, restore_rng_state, set_seed


def build_model(cfg: dict, *, in_dim: int, num_classes: int) -> torch.nn.Module:
    """根据配置创建模型实例。

    参数:
        cfg: 包含模型配置的字典
        in_dim: 输入特征维度（即 PXRD 信号的采样点数）
        num_classes: 分类类别数（空间群为 230，晶系为 7）

    返回:
        PyTorch 模型实例

    异常:
        ValueError: 当模型名称未知时抛出
    """
    name = cfg["model"]["name"].lower()
    if name == "resnet1d":
        return ResNet1D(num_classes=num_classes, **cfg["model"].get("resnet1d", {}))
    if name == "convnext1d":
        return ConvNeXt1D(num_classes=num_classes, **cfg["model"].get("convnext1d", {}))
    if name == "dual_plane_mamba":
        return DualPlaneMambaClassifier(
            in_dim=in_dim,
            num_classes=num_classes,
            **cfg["model"].get("dual_plane_mamba", {}),
        )
    if name == "xrd_ctm":
        return XRDCTMClassifier(
            in_dim=in_dim,
            num_classes=num_classes,
            **cfg["model"].get("xrd_ctm", {}),
        )
    if name == "bigru_patch":
        return BiGRUPatchClassifier(
            in_dim=in_dim,
            num_classes=num_classes,
            **cfg["model"].get("bigru_patch", {}),
        )
    if name == "patchtst":
        return PatchTSTClassifier(
            in_dim=in_dim,
            num_classes=num_classes,
            **cfg["model"].get("patchtst", {}),
        )
    raise ValueError(f"unknown model: {name!r}")


def cosine_lr(
    step: int,
    warmup: int,
    total: int,
    base_lr: float,
    min_lr: float = 0.0,
) -> float:
    """余弦退火学习率调度器。

    参数:
        step: 当前训练步数（epoch 编号）
        warmup: 预热阶段的 epoch 数
        total: 总训练 epoch 数
        base_lr: 基础学习率
        min_lr: 余弦退火阶段的最低学习率

    返回:
        当前步的学习率值

    说明:
        - 在预热阶段，学习率从很小的值线性增加到 base_lr
        - 预热结束后，使用余弦退火公式逐渐降低学习率
        - 余弦公式在 base_lr 和 min_lr 之间插值
    """
    if min_lr < 0 or min_lr > base_lr:
        raise ValueError("scheduler.min_lr must be between 0 and optim.lr")
    if step < warmup:
        return base_lr * (step + 1) / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (base_lr - min_lr) * cosine


def build_balanced_sampler(
    cfg: dict,
    *,
    labels_csv: Path,
    train_rows,
    task: str,
    class_counts,
) -> WeightedRandomSampler | None:
    """构建可选的类均衡采样器。"""
    sampler_cfg = cfg.get("sampler", {})
    name = sampler_cfg.get("name", "none").lower()
    if name in {"none", "shuffle", ""}:
        return None
    if name != "class_balanced":
        raise ValueError(f"unknown sampler: {name!r}")

    labels = torch.tensor(labels_for_rows(labels_csv, train_rows, task), dtype=torch.long)
    counts = torch.tensor(class_counts, dtype=torch.float64)
    power = float(sampler_cfg.get("power", 0.5))
    if power < 0:
        raise ValueError("sampler.power must be non-negative")
    sample_weights = torch.pow(torch.clamp(counts[labels], min=1.0), -power)
    sample_weights = sample_weights / sample_weights.mean()

    num_samples = sampler_cfg.get("num_samples")
    if num_samples is None:
        multiplier = float(sampler_cfg.get("num_samples_multiplier", 1.0))
        num_samples = int(round(len(train_rows) * multiplier))
    num_samples = int(num_samples)
    if num_samples <= 0:
        raise ValueError("sampler.num_samples must be positive")
    replacement = bool(sampler_cfg.get("replacement", True))
    if not replacement and num_samples > len(train_rows):
        raise ValueError(
            "sampler.num_samples cannot exceed the training set size "
            "when replacement is false"
        )

    generator = torch.Generator()
    generator.manual_seed(int(cfg["experiment"].get("seed", 42)))
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=num_samples,
        replacement=replacement,
        generator=generator,
    )


def metric_value(
    train_stats,
    val_stats,
    monitor: str,
    checkpoint_cfg: dict | None = None,
) -> float:
    """返回 checkpoint 监控指标。"""
    checkpoint_cfg = checkpoint_cfg or {}
    balanced_cfg = checkpoint_cfg.get("balanced_metric", {})
    acc1_weight = float(balanced_cfg.get("acc1_weight", 0.5))
    macro_weight = float(balanced_cfg.get("macro_acc1_weight", 0.5))
    if acc1_weight < 0 or macro_weight < 0:
        raise ValueError("balanced_metric weights must be non-negative")
    balanced_weight_sum = acc1_weight + macro_weight
    if balanced_weight_sum <= 0:
        raise ValueError("at least one balanced_metric weight must be positive")
    balanced_acc1_macro = (
        acc1_weight * val_stats.acc1 + macro_weight * val_stats.macro_acc1
    ) / balanced_weight_sum

    metrics = {
        "train_loss": train_stats.loss,
        "train_acc1": train_stats.acc1,
        "train_acc5": train_stats.acc5,
        "val_loss": val_stats.loss,
        "val_acc1": val_stats.acc1,
        "val_acc5": val_stats.acc5,
        "val_macro_acc1": val_stats.macro_acc1,
        "val_rare_acc1": val_stats.rare_acc1,
        "val_balanced_acc1_macro": balanced_acc1_macro,
    }
    if monitor not in metrics:
        raise ValueError(
            f"unknown checkpoint monitor: {monitor!r}; "
            f"choose one of {sorted(metrics)}"
        )
    return metrics[monitor]


def init_wandb(cfg: dict, run_dir: Path):
    """Initialize an optional W&B run from config."""
    wandb_cfg = cfg.get("logging", {}).get("wandb", {})
    if not wandb_cfg.get("enabled", False):
        return None

    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError(
            "W&B logging is enabled but `wandb` is not installed. "
            "Run `pip install -r requirements.txt` or set "
            "`logging.wandb.enabled: false`."
        ) from exc

    wandb_dir = Path(wandb_cfg.get("dir", "wandb"))
    wandb_dir.mkdir(parents=True, exist_ok=True)

    init_kwargs = {
        "project": wandb_cfg.get("project"),
        "entity": wandb_cfg.get("entity"),
        "name": wandb_cfg.get("name") or run_dir.name,
        "group": wandb_cfg.get("group"),
        "job_type": wandb_cfg.get("job_type", "train"),
        "notes": wandb_cfg.get("notes"),
        "tags": wandb_cfg.get("tags"),
        "config": cfg,
        "dir": str(wandb_dir),
        "mode": wandb_cfg.get("mode", "online"),
        "save_code": bool(wandb_cfg.get("save_code", True)),
    }
    init_kwargs = {k: v for k, v in init_kwargs.items() if v is not None}
    run = wandb.init(**init_kwargs)
    run.summary["monitor"] = cfg["checkpoint"].get("monitor", "val_acc1")
    return run


def build_optimizer(
    cfg: dict,
    model: torch.nn.Module,
) -> torch.optim.Optimizer:
    """Build the AdamW optimizer used by all retained configs."""
    optim_cfg = cfg.get("optim", {})
    name = optim_cfg.get("name", "adamw").lower()
    if name != "adamw":
        raise ValueError(f"unsupported optimizer: {name!r}; expected 'adamw'")
    decay, no_decay = [], []
    for param_name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        leaf = param_name.rsplit(".", 1)[-1]
        if (param.ndim <= 1 or leaf in {"bias", "A_log", "D", "dt_bias"}
                or getattr(param, "_no_weight_decay", False)):
            no_decay.append(param)
        else:
            decay.append(param)
    return torch.optim.AdamW(
        [{"params": decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=float(optim_cfg["lr"]),
        weight_decay=float(optim_cfg.get("weight_decay", 0.0)),
        betas=tuple(optim_cfg.get("betas", [0.9, 0.999])),
        eps=float(optim_cfg.get("eps", 1e-8)),
        fused=optim_cfg.get("fused"),
    )


@torch.no_grad()
def fixed_bn_inputs(train_ds, calibration, batch_size, device, mode):
    n = int(calibration["num_samples"])
    seed = int(calibration["seed"])
    if not 0 < n <= len(train_ds) or n % batch_size:
        raise ValueError("BN calibration requires full batches sampled without replacement from train")
    if train_ds.transform is not None:
        raise ValueError("BN calibration requires a deterministic dataset before batch augmentation")
    indices = torch.randperm(len(train_ds), generator=torch.Generator().manual_seed(seed))[:n]
    # Match the training mixture without advancing the training augmentation stream.
    augment = ExperimentalAugment(mode, train_ds.signal_length, device, seed + 1) if mode else None
    batches = []
    for group in indices.split(batch_size):
        x = torch.stack([train_ds[i][0] for i in group.tolist()]).to(device)
        batches.append(augment(x) if augment is not None else x)
    return batches


@torch.no_grad()
def calibrated_model(model, batches):
    calibrated = copy.deepcopy(model).eval()
    layers = [m for m in calibrated.modules() if isinstance(m, torch.nn.BatchNorm1d)]
    if not layers:
        raise ValueError("BN calibration requested for a model without BatchNorm1d")
    for layer in layers:
        layer.reset_running_stats()
        layer.momentum = None
        layer.train()
    for x in batches:
        with torch.amp.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
            calibrated(x)
    return calibrated.eval()


def training_fingerprints(cfg: dict) -> dict[str, str]:
    files = {str(p.relative_to(PROJECT_ROOT)): p for p in (PROJECT_ROOT / "src").glob("*.py")}
    files["scripts/train.py"] = Path(__file__)
    files.update(spectra=Path(cfg["data"]["root"]) / "pxrd.npy",
                 labels=Path(cfg["data"]["root"]) / "labels.csv",
                 splits=Path(cfg["data"]["splits_csv"]))
    hashes = {}
    for name, path in files.items():
        with path.open("rb") as stream:
            hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashes


def main():
    """主训练流程。"""
    # ---------- 命令行参数解析 ----------
    ap = argparse.ArgumentParser(description="训练 PXRD 分类模型")
    ap.add_argument("--config", help="YAML 配置文件路径；恢复时可直接采用断点内的配置")
    ap.add_argument("--resume", type=Path, help="从 last.pt 的下一轮恢复训练")
    ap.add_argument("--stop-after-epoch", type=int, help="指定完整轮次后暂停，不改变学习率日程")
    ap.add_argument("--clean-control", action="store_true", help="关闭实验扰动训练，保留同划分的两组验证")
    args = ap.parse_args()
    if not args.config and not args.resume:
        ap.error("Specify --config or --resume")
    if args.resume and args.clean_control:
        ap.error("Cannot change the training protocol while resuming")
    resume = None
    if args.resume:
        resume = torch.load(args.resume, map_location="cpu", weights_only=True)
        if resume.get("resume_version") != 1:
            ap.error("This is not a resumable last.pt; use the full training checkpoint")
        if resume["training_complete"]:
            ap.error("This run already finished or reached early stopping")
        if args.config and load_config(args.config) != resume["config"]:
            ap.error("Resume requires the original training configuration")

    # ---------- 加载配置并设置随机种子 ----------
    cfg = resume["config"] if resume else load_config(args.config)
    if args.clean_control:
        if not cfg["data"].get("experimental_augmentation"):
            ap.error("--clean-control requires experimental_augmentation")
        cfg["data"].pop("experimental_augmentation")
        cfg["experiment"]["name"] = "clean_control_" + cfg["experiment"]["name"]
        wandb_cfg = cfg.get("logging", {}).get("wandb", {})
        wandb_cfg["tags"] = [cfg["experiment"]["name"], "clean_control"]
        wandb_cfg["notes"] = "Unaugmented control on the same deduplicated split."
    seed = int(cfg["experiment"].get("seed", 42))
    set_seed(seed)

    # ---------- 选择计算设备 ----------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configure_backend(cfg, device)
    print(f"Device: {device}")
    save_last = bool(cfg["checkpoint"].get("save_last", False))
    save_best_robust = bool(cfg["checkpoint"].get("save_best_robust", False))
    if args.stop_after_epoch is not None and (
        not save_last or not 0 < args.stop_after_epoch <= int(cfg["train"]["epochs"])
    ):
        ap.error("--stop-after-epoch requires save_last and a valid epoch within the original schedule")
    fingerprints = training_fingerprints(cfg) if save_last or resume else {}
    if resume:
        if fingerprints != resume["fingerprints"]:
            ap.error("Training data, split or source code changed; resume from the original snapshot")
        if device.type != resume["device_type"]:
            ap.error("Resume requires the original device type")
        if args.stop_after_epoch is not None and args.stop_after_epoch <= resume["epoch"] + 1:
            ap.error("--stop-after-epoch must be later than the saved epoch")

    # ========== 数据加载 ==========
    # 加载预先划分好的训练/验证/测试集索引
    splits = load_splits(cfg["data"]["splits_csv"])
    task = cfg["data"]["task"]
    monitor = cfg["checkpoint"].get("monitor", "val_acc1")
    monitor_mode = cfg["checkpoint"].get("mode", "max")
    if monitor_mode not in {"max", "min"}:
        raise ValueError(f"unknown checkpoint mode: {monitor_mode!r}")

    # 创建 PyTorch Dataset 对象
    train_ds = PXRDDataset(cfg["data"]["root"], rows=splits["train"], task=task)
    val_ds   = PXRDDataset(cfg["data"]["root"], rows=splits["val"],   task=task)
    model_cfg = cfg["model"].get(cfg["model"]["name"].lower(), {})
    theta_min = float(model_cfg.get("theta_min", 5.0))
    theta_max = float(model_cfg.get("theta_max", 90.0))
    train_augment = build_augment_from_config(
        cfg["data"].get("augment"), signal_length=train_ds.signal_length,
        theta_min=theta_min, theta_max=theta_max,
    )
    mode = cfg["data"].get("experimental_augmentation")
    batch_augment = None
    if mode:
        if train_augment is not None:
            raise ValueError("Use only one augmentation protocol per run")
        batch_augment = ExperimentalAugment(mode, train_ds.signal_length, device, seed + 9000)
        print(f"Experimental augmentation: {mode} (train only)")
    train_ds.transform = train_augment
    if save_last and train_augment is not None and cfg["data"]["num_workers"] > 0:
        raise ValueError("Resumable Dataset augmentation requires num_workers=0; batch augmentation is supported")
    if train_augment is not None:
        print("Augment: lattice_scale/intensity/broaden enabled (train only)")
    if len(train_ds) == 0:
        raise ValueError("train split is empty")
    if monitor.startswith("val_") and len(val_ds) == 0:
        raise ValueError(f"{monitor} requires a non-empty validation split")

    labels_csv = Path(cfg["data"]["root"]) / "labels.csv"
    loss_name = cfg["loss"]["name"].lower()
    sampler_name = cfg.get("sampler", {}).get("name", "none").lower()
    class_counts = class_counts_for_rows(labels_csv, train_ds.rows, task)
    metrics_cfg = cfg.get("metrics", {})
    rare_max_count = int(metrics_cfg.get("rare_max_train_count", 100))
    rare_min_count = int(metrics_cfg.get("rare_min_train_count", 1))
    rare_classes = rare_classes_from_counts(
        class_counts,
        max_count=rare_max_count,
        min_count=rare_min_count,
    )

    train_sampler = build_balanced_sampler(
        cfg,
        labels_csv=labels_csv,
        train_rows=train_ds.rows,
        task=task,
        class_counts=class_counts,
    )

    # DataLoader 公共参数
    common = dict(
        batch_size=cfg["data"]["batch_size"],       # 每批次样本数
        num_workers=cfg["data"]["num_workers"],     # 数据加载线程数
        pin_memory=cfg["data"]["pin_memory"],       # 固定内存加速 GPU 读取
        persistent_workers=cfg["data"]["num_workers"] > 0,  # 保持 worker 进程
    )
    if cfg["data"]["num_workers"] > 0:
        common["prefetch_factor"] = cfg["data"].get("prefetch_factor", 2)

    batch_size = int(cfg["data"]["batch_size"])
    perturb_seed = cfg["data"].get("perturbed_val_seed")
    shuffle_generator = None
    if perturb_seed is not None or save_last:
        shuffle_generator = torch.Generator().manual_seed(seed + 5000)
    # 重建 worker 不应额外消耗打乱顺序或模型的随机流。
    worker_generator = torch.Generator().manual_seed(seed + 6000) if save_last else shuffle_generator
    val_generator = torch.Generator().manual_seed(seed + 7000) if save_last else None
    if save_last and train_sampler is None:
        train_sampler = RandomSampler(train_ds, generator=shuffle_generator)

    def make_train_loader(sampler):
        train_epoch_samples = len(sampler) if sampler is not None else len(train_ds)
        drop_last = bool(cfg["train"].get("drop_last", True))
        drop_last = drop_last and train_epoch_samples >= batch_size
        return DataLoader(
            train_ds,
            shuffle=sampler is None,
            sampler=sampler,
            generator=worker_generator,
            drop_last=drop_last,
            **common,
        )

    # 创建训练和验证数据加载器
    train_loader = make_train_loader(train_sampler)
    val_loader = DataLoader(val_ds, shuffle=False, drop_last=False, generator=val_generator, **common)
    perturbed_loader = None
    if save_best_robust and perturb_seed is None:
        raise ValueError("save_best_robust requires fixed perturbed validation")
    if perturb_seed is not None:
        print(f"Preparing fixed perturbed validation: seed={perturb_seed}, n={len(val_ds)}", flush=True)
        perturbed_ds = fixed_perturbed_validation(val_ds, int(perturb_seed), theta_min, theta_max)
        perturbed_loader = DataLoader(
            perturbed_ds, batch_size=batch_size, shuffle=False, pin_memory=common["pin_memory"],
            generator=torch.Generator().manual_seed(int(perturb_seed)),
        )

    bn_inputs = None
    if "bn_calibration" in cfg:
        bn_inputs = fixed_bn_inputs(train_ds, cfg["bn_calibration"], batch_size, device, mode)
        print(f"BN calibration: {len(bn_inputs) * batch_size} fixed training spectra, augmentation={mode}")

    print(f"Task: {task}  num_classes={train_ds.num_classes}")
    print(f"  train: {len(train_ds):,}  |  val: {len(val_ds):,}")
    print(f"Sampler: {sampler_name}")
    print(
        f"Rare classes: {len(rare_classes)} "
        f"(train count {rare_min_count}-{rare_max_count})"
    )

    # ========== 模型构建 ==========
    # 根据配置创建模型并移动到指定设备
    model = build_model(cfg, in_dim=train_ds.signal_length,
                        num_classes=train_ds.num_classes).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {cfg['model']['name']}  ({n_params/1e6:.1f}M params)")
    if hasattr(model, "sa_branch") and getattr(model, "sa_branch") is not None:
        print(f"  SA mixer backend: {model.sa_branch.actual_mamba_backend}")
    if hasattr(model, "wa_branch") and getattr(model, "wa_branch") is not None:
        print(f"  WA mixer backend: {model.wa_branch.actual_mamba_backend}")
    if hasattr(model, "actual_mamba_backend"):
        print(f"  XRD-CTM Mamba backend: {model.actual_mamba_backend}")

    raw_model = model
    if cfg.get("performance", {}).get("compile", False) and device.type == "cuda":
        compile_mode = cfg.get("performance", {}).get("compile_mode", "default")
        model = torch.compile(raw_model, mode=compile_mode)
        print(f"torch.compile: enabled mode={compile_mode}")
    elif cfg.get("performance", {}).get("compile", False):
        print("torch.compile: skipped because CUDA is not available")

    # ========== 损失函数构建 ==========
    # 创建损失函数
    loss_fn = build_loss_from_config(
        cfg["loss"],
        class_counts=class_counts,
    ).to(device)
    print(f"Loss: {loss_name}")

    # ========== 优化器和学习率调度器 ==========
    optimizer = build_optimizer(cfg, raw_model)
    print(f"Optimizer: {cfg.get('optim', {}).get('name', 'adamw')}")
    print(f"AMP: enabled={device.type == 'cuda'} dtype=torch.bfloat16")

    epochs = cfg["train"]["epochs"]                              # 训练轮数
    warmup_epochs = cfg.get("scheduler", {}).get("warmup_epochs", 0)  # 预热轮数
    base_lr = float(cfg["optim"]["lr"])
    min_lr = float(cfg.get("scheduler", {}).get("min_lr", 0.0))

    loss_cfg = cfg.get("loss", {})
    auxiliary_weight = float(loss_cfg.get("auxiliary_weight", 0.0))
    if auxiliary_weight < 0:
        raise ValueError("loss.auxiliary_weight must be non-negative")
    if auxiliary_weight:
        print(f"Auxiliary branch loss weight: {auxiliary_weight}")
    ldam_drw_start_epoch = loss_cfg.get("ldam_drw_start_epoch")
    if ldam_drw_start_epoch is not None:
        ldam_drw_start_epoch = int(ldam_drw_start_epoch)
        if ldam_drw_start_epoch <= 0:
            raise ValueError("loss.ldam_drw_start_epoch must be positive")
    ldam_drw_active = bool(loss_cfg.get("ldam_use_class_weights", False))
    if hasattr(loss_fn, "set_class_weights"):
        loss_fn.set_class_weights(ldam_drw_active)
        if ldam_drw_start_epoch is not None:
            print(f"LDAM-DRW: class weights start at epoch {ldam_drw_start_epoch}")
    elif ldam_drw_start_epoch is not None:
        raise ValueError("loss.ldam_drw_start_epoch is only valid for LDAM loss")

    # ========== W&B 日志记录设置 ==========
    run_name = cfg["experiment"]["name"]
    run_id = args.resume.resolve().parent.name if resume else f"{run_name}_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir = Path("runs") / run_id
    ckpt_dir = args.resume.resolve().parent if resume else Path(cfg["checkpoint"]["out_dir"]) / run_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    print(f"Checkpoints: {ckpt_dir}")

    wandb_run = init_wandb(cfg, run_dir)
    if wandb_run is not None:
        print(f"W&B: {wandb_run.url}")

    def validate(candidate, train_stats):
        clean = evaluate(candidate, val_loader, loss_fn, device, rare_classes=rare_classes)
        results = {"val": clean}
        if perturbed_loader is not None:
            results["perturbed"] = evaluate(candidate, perturbed_loader, loss_fn, device, rare_classes=rare_classes)
        values = {}
        for prefix, stats in results.items():
            values.update({
                f"{prefix}_loss": stats.loss,
                f"{prefix}_acc1": stats.acc1,
                f"{prefix}_acc5": stats.acc5,
                f"{prefix}_macro_acc1": stats.macro_acc1,
                f"{prefix}_rare_acc1": stats.rare_acc1,
                f"{prefix}_balanced_acc1_macro": metric_value(
                    train_stats, stats, "val_balanced_acc1_macro", cfg["checkpoint"],
                ),
            })
        if perturbed_loader is not None:
            values["acc1_gap"] = clean.acc1 - results["perturbed"].acc1
        return clean, values

    # ========== 训练循环 ==========
    best_score = -float("inf") if monitor_mode == "max" else float("inf")
    early_cfg = cfg.get("early_stopping", {})
    early_enabled = bool(early_cfg.get("enabled", False))
    early_patience = int(early_cfg.get("patience", 15))
    early_min_delta = float(early_cfg.get("min_delta", 0.0))
    early_start_epoch = int(early_cfg.get("start_epoch", 0))
    if early_enabled:
        if early_patience <= 0:
            raise ValueError("early_stopping.patience must be positive")
        if early_min_delta < 0:
            raise ValueError("early_stopping.min_delta must be non-negative")
        print(
            "Early stopping: "
            f"monitor={monitor} patience={early_patience} "
            f"min_delta={early_min_delta} start_epoch={early_start_epoch}"
        )
    epochs_without_improvement = 0
    elapsed_training = 0.0
    start_epoch = 0
    stopping_score = best_score
    best_robust_score = -float("inf")
    random_generators = {
        name: g for name, g in {
            "shuffle": shuffle_generator, "worker": worker_generator,
            "val_worker": val_generator,
            "sampler": getattr(train_sampler, "generator", None),
            "augmentation": batch_augment.generator if batch_augment is not None else None,
            "perturbed_val": perturbed_loader.generator if perturbed_loader is not None else None,
        }.items() if g is not None
    }
    if resume:
        raw_model.load_state_dict(resume["model_state"], strict=True)
        optimizer.load_state_dict(resume["optimizer_state"])
        loss_fn.load_state_dict(resume["loss_state"], strict=True)
        ldam_drw_active = resume["ldam_drw_active"]
        if hasattr(loss_fn, "set_class_weights"):
            loss_fn.set_class_weights(ldam_drw_active)
        start_epoch = resume["epoch"] + 1
        best_score = resume["best_score"]
        best_robust_score = resume["best_robust_score"]
        stopping_score = resume["stopping_score"]
        epochs_without_improvement = resume["epochs_without_improvement"]
        elapsed_training = resume["elapsed_training"]
        if resume["scheduler_state"] != {"next_epoch": start_epoch, "total_epochs": epochs,
                                          "warmup_epochs": warmup_epochs, "base_lr": base_lr, "min_lr": min_lr}:
            raise ValueError("Checkpoint learning-rate schedule does not match the original run")
        history_path = ckpt_dir / "validation.csv"
        if history_path.exists():
            with history_path.open(newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                fields = reader.fieldnames
                history = [r for r in reader if int(r["epoch"]) <= start_epoch]
            # 上次中断可能发生在日志写入后、last.pt 替换前。
            with history_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerows(history)
        restore_rng_state(resume["rng_state"], random_generators)
        print(f"Resuming after epoch {start_epoch}; original schedule and patience restored", flush=True)
        del resume
    for epoch in range(start_epoch, epochs):
        epoch_num = epoch + 1
        if (
            ldam_drw_start_epoch is not None
            and epoch_num >= ldam_drw_start_epoch
            and not ldam_drw_active
        ):
            loss_fn.set_class_weights(True)
            ldam_drw_active = True
            print(f"LDAM-DRW: enabled class weights at epoch {epoch_num}", flush=True)

        # 更新学习率（使用余弦退火调度器）
        if cfg["scheduler"]["name"] == "cosine":
            lr = cosine_lr(
                epoch,
                warmup_epochs,
                epochs,
                base_lr,
                min_lr,
            )
            for g in optimizer.param_groups:
                g["lr"] = lr
        else:
            lr = base_lr

        contrastive_weight, contrastive_temperature, contrastive_embedding_key = (
            supervised_contrastive_config(loss_cfg, epoch=epoch_num)
        )
        t0 = time.time()

        # 训练一个 epoch
        train_stats = train_one_epoch(
            model, train_loader, optimizer, loss_fn, device,
            grad_clip=cfg["train"].get("grad_clip", 1.0),  # 梯度裁剪阈值
            auxiliary_weight=auxiliary_weight,
            contrastive_weight=contrastive_weight,
            contrastive_temperature=contrastive_temperature,
            contrastive_embedding_key=contrastive_embedding_key,
            rare_classes=rare_classes,
            batch_augment=batch_augment,
        )
        elapsed_training += time.time() - t0
        selection_model = raw_model
        val_stats, metrics = validate(model, train_stats)
        if bn_inputs is not None:
            raw_metrics = {f"raw_{key}": value for key, value in metrics.items()}
            selection_model = calibrated_model(raw_model, bn_inputs)
            val_stats, metrics = validate(selection_model, train_stats)
            metrics.update(raw_metrics)
        metrics["train_elapsed_sec"] = elapsed_training
        dt = time.time() - t0

        # 打印训练统计信息
        balanced_score = metrics["val_balanced_acc1_macro"]
        score = metric_value(train_stats, val_stats, monitor, cfg["checkpoint"])
        extra_parts = [
            f"drw={'on' if ldam_drw_active else 'off'}",
            f"rare={val_stats.rare_acc1:.4f}",
        ]
        if bn_inputs is not None:
            extra_parts.append(f"raw_val_acc1={metrics['raw_val_acc1']:.4f} bn_calibrated=on")
        if perturbed_loader is not None:
            extra_parts.append(
                f"perturbed_acc1={metrics['perturbed_acc1']:.4f} "
                f"perturbed_macro={metrics['perturbed_macro_acc1']:.4f}"
            )
        if perturbed_loader is not None or bn_inputs is not None:
            record = {
                "epoch": epoch_num, "lr": lr, "train_loss": train_stats.loss,
                "train_acc1": train_stats.acc1, "epoch_time_sec": dt, **metrics,
            }
            with (ckpt_dir / "validation.csv").open("a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=record.keys())
                if epoch_num == 1:
                    writer.writeheader()
                writer.writerow(record)
        if train_stats.contrastive_loss:
            extra_parts.append(
                f"supcon={train_stats.contrastive_loss:.4f}"
                f"x{contrastive_weight:.3f}"
            )
        print(f"epoch {epoch+1:3d}/{epochs}  "
              f"lr={lr:.2e}  "
              f"train loss={train_stats.loss:.4f} acc1={train_stats.acc1:.4f}  "
              f"val loss={val_stats.loss:.4f} acc1={val_stats.acc1:.4f} "
              f"acc5={val_stats.acc5:.4f} "
              f"macro={val_stats.macro_acc1:.4f} "
              f"{' '.join(extra_parts)} "
              f"balanced={balanced_score:.4f}  "
              f"{monitor}={score:.4f}  "
              f"({dt:.0f}s)",
              flush=True)

        if wandb_run is not None:
            wandb_run.log({
                "epoch": epoch + 1,
                "ldam_drw": int(ldam_drw_active),
                "lr": lr,
                "train_loss": train_stats.loss,
                "train_acc1": train_stats.acc1,
                "train_acc5": train_stats.acc5,
                "train_contrastive_loss": train_stats.contrastive_loss,
                "train_contrastive_weight": contrastive_weight,
                "epoch_time_sec": dt,
                **metrics,
            }, step=epoch + 1)

        if not math.isfinite(score):
            raise ValueError(f"Non-finite checkpoint score: {monitor}={score}")
        is_better = score > best_score if monitor_mode == "max" else score < best_score
        # min_delta 只决定是否重置早停计数，不丢弃实际最好的权重。
        significant = (score > stopping_score + early_min_delta if monitor_mode == "max"
                       else score < stopping_score - early_min_delta)
        if significant:
            stopping_score = score
            epochs_without_improvement = 0
        elif early_enabled and epoch_num >= early_start_epoch:
            epochs_without_improvement += 1
        stopped_early = early_enabled and epochs_without_improvement >= early_patience
        payload = {
            "epoch": epoch, "model_state": selection_model.state_dict(), "config": cfg,
            "bn_calibrated": bn_inputs is not None, "rare_classes": sorted(rare_classes),
            "rare_max_train_count": rare_max_count, "rare_min_train_count": rare_min_count,
            "monitor": monitor, "monitor_score": score, "ldam_drw_active": ldam_drw_active,
            **metrics,
        }
        if is_better:
            best_score = score
            if wandb_run is not None:
                wandb_run.summary.update({
                    "best_epoch": epoch_num, "best_monitor_score": best_score,
                    f"best_{monitor}": best_score, "best_val_acc1": val_stats.acc1,
                    "best_val_acc5": val_stats.acc5, "best_val_macro_acc1": val_stats.macro_acc1,
                    "best_val_rare_acc1": val_stats.rare_acc1,
                    "best_val_balanced_acc1_macro": balanced_score,
                })
            if cfg["checkpoint"].get("save_best", True):
                atomic_torch_save(payload, ckpt_dir / "best.pt")
        if save_best_robust:
            robust_score = metrics["perturbed_balanced_acc1_macro"]
            if not math.isfinite(robust_score):
                raise ValueError("Non-finite perturbed validation score")
            if robust_score > best_robust_score:
                best_robust_score = robust_score
                atomic_torch_save({**payload, "monitor": "perturbed_balanced_acc1_macro",
                                   "monitor_score": robust_score}, ckpt_dir / "best_robust.pt")
                if wandb_run is not None:
                    wandb_run.summary.update({"best_robust_epoch": epoch_num, "best_robust_score": robust_score})
        if save_last:
            atomic_torch_save({
                # Resume from the training BN buffers, not the evaluation-only copy.
                **payload, "model_state": raw_model.state_dict(), "bn_calibrated": False,
                "resume_version": 1, "device_type": device.type,
                "optimizer_state": optimizer.state_dict(), "loss_state": loss_fn.state_dict(),
                "scheduler_state": {"next_epoch": epoch_num, "total_epochs": epochs,
                                    "warmup_epochs": warmup_epochs, "base_lr": base_lr, "min_lr": min_lr},
                "best_score": best_score, "best_robust_score": best_robust_score,
                "stopping_score": stopping_score, "epochs_without_improvement": epochs_without_improvement,
                "elapsed_training": elapsed_training, "rng_state": capture_rng_state(random_generators),
                "fingerprints": fingerprints, "training_complete": stopped_early or epoch_num >= epochs,
                "stopped_early": stopped_early,
            }, ckpt_dir / "last.pt")
        if stopped_early:
            print(f"Early stopping at epoch {epoch_num}: no {monitor} improvement for {early_patience} epochs.", flush=True)
            break
        if args.stop_after_epoch is not None and epoch_num >= args.stop_after_epoch:
            print(f"Paused after epoch {epoch_num}; continue with --resume {ckpt_dir / 'last.pt'}", flush=True)
            break

    if wandb_run is not None:
        wandb_run.finish()
    print(f"Best {monitor}: {best_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
