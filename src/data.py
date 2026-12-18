"""数据集封装和训练/验证/测试划分工具。

本模块提供两个主要功能：
1. PXRDDataset 类：基于内存映射的 PyTorch Dataset，
   用于加载预处理好的 pxrd.npy + labels.csv 数据。
2. make_stratified_split / load_splits 函数：
   分层划分生成器，确保每个空间群在各个划分中的比例一致。
   对于样本数过少的空间群（少于 min_per_class），全部划入训练集。
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, TensorDataset

from .coordinates import q_grid, two_theta_grid


# =====================================================================
# 训练增强（对称性保持）
# =====================================================================


class PXRDAugment:
    """对称性保持的 PXRD 训练时增强。

    三种变换均不改变空间群标签：

    1. 晶格等比缩放：d 乘以 s 时峰位 Q 变为 Q/s，在等 Q 网格上做三次样条重采样。
    2. 强度扰动：随机 gamma 幂次 + 低频平滑包络，模拟择优取向/织构
       对相对峰强的影响（峰位不动）。
    3. 峰宽展宽：随机 σ 的高斯核卷积，模拟晶粒尺寸减小带来的峰形加宽。

    变换后重新归一化到 max=1，与预处理约定一致。
    """

    def __init__(
        self,
        *,
        signal_length: int = 10824,
        theta_min: float = 5.0,
        theta_max: float = 90.0,
        lattice_scale_prob: float = 0.7,
        lattice_scale_delta: float = 0.03,
        intensity_prob: float = 0.5,
        gamma_range: tuple[float, float] = (0.7, 1.4),
        envelope_amp: float = 0.25,
        envelope_nodes: int = 8,
        broaden_prob: float = 0.3,
        broaden_max_sigma: float = 5.0,
    ) -> None:
        if signal_length <= 1:
            raise ValueError("signal_length must be greater than 1")
        for prob in (lattice_scale_prob, intensity_prob, broaden_prob):
            if not 0.0 <= prob <= 1.0:
                raise ValueError("augmentation probabilities must be in [0, 1]")
        if lattice_scale_delta < 0 or lattice_scale_delta >= 0.5:
            raise ValueError("lattice_scale_delta must satisfy 0 <= delta < 0.5")
        if len(gamma_range) != 2 or gamma_range[0] <= 0 or gamma_range[0] > gamma_range[1]:
            raise ValueError("gamma_range must be (low, high) with 0 < low <= high")
        if envelope_amp < 0 or envelope_amp >= 1.0:
            raise ValueError("envelope_amp must satisfy 0 <= amp < 1")
        if envelope_nodes < 2:
            raise ValueError("envelope_nodes must be at least 2")
        if broaden_max_sigma < 0:
            raise ValueError("broaden_max_sigma must be non-negative")

        self.signal_length = int(signal_length)
        self.theta_min = float(theta_min)
        self.theta_max = float(theta_max)
        self.lattice_scale_prob = float(lattice_scale_prob)
        self.lattice_scale_delta = float(lattice_scale_delta)
        self.intensity_prob = float(intensity_prob)
        self.gamma_range = (float(gamma_range[0]), float(gamma_range[1]))
        self.envelope_amp = float(envelope_amp)
        self.envelope_nodes = int(envelope_nodes)
        self.broaden_prob = float(broaden_prob)
        self.broaden_max_sigma = float(broaden_max_sigma)

        self._q_grid = q_grid(self.signal_length, self.theta_min, self.theta_max)

    def _lattice_scale(self, x: torch.Tensor) -> torch.Tensor:
        delta = self.lattice_scale_delta
        s = float(torch.empty(1).uniform_(1.0 - delta, 1.0 + delta))
        if s == 1.0:
            return x
        # d' = s·d ⇒ I'(Q) = I(s·Q)；超出原始 Q 覆盖范围的点不生成虚假峰。
        source_q = self._q_grid * s
        inside = (source_q >= self._q_grid[0]) & (source_q <= self._q_grid[-1])
        intensity = x.numpy()
        spline = CubicSpline(self._q_grid, intensity, extrapolate=False)
        out = np.zeros_like(intensity)
        out[inside] = spline(source_q[inside]).clip(min=0.0)
        return torch.from_numpy(out)

    def _intensity_perturb(self, x: torch.Tensor) -> torch.Tensor:
        low, high = self.gamma_range
        gamma = float(torch.empty(1).uniform_(low, high))
        out = x.clamp_min(0.0).pow(gamma)
        if self.envelope_amp > 0:
            nodes = 1.0 + torch.empty(self.envelope_nodes).uniform_(
                -self.envelope_amp, self.envelope_amp
            )
            envelope = F.interpolate(
                nodes.view(1, 1, -1),
                size=self.signal_length,
                mode="linear",
                align_corners=True,
            ).view(-1)
            out = out * envelope
        return out

    def _broaden(self, x: torch.Tensor) -> torch.Tensor:
        sigma = float(torch.empty(1).uniform_(0.0, self.broaden_max_sigma))
        if sigma < 0.3:
            return x
        radius = max(1, int(3.0 * sigma))
        offsets = torch.arange(-radius, radius + 1, dtype=torch.float32)
        kernel = torch.exp(-0.5 * (offsets / sigma) ** 2)
        kernel = kernel / kernel.sum()
        return F.conv1d(
            x.view(1, 1, -1), kernel.view(1, 1, -1), padding=radius
        ).view(-1)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.signal_length:
            raise ValueError(
                f"signal length mismatch: got {x.shape[-1]}, "
                f"expected {self.signal_length}"
            )
        if self.lattice_scale_prob > 0 and float(torch.rand(1)) < self.lattice_scale_prob:
            x = self._lattice_scale(x)
        if self.intensity_prob > 0 and float(torch.rand(1)) < self.intensity_prob:
            x = self._intensity_perturb(x)
        if self.broaden_prob > 0 and float(torch.rand(1)) < self.broaden_prob:
            x = self._broaden(x)
        peak = float(x.max())
        if peak > 0:
            x = x / peak
        return x


class ExperimentalAugment:
    """在训练批次上模拟实验扰动，独立采样以免改变 dropout 和样本顺序。"""

    def __init__(self, mode: str, signal_length: int, device: torch.device, seed: int):
        if mode not in {"noise", "background", "noise_background", "mixed"}:
            raise ValueError(f"Unknown experimental augmentation: {mode}")
        self.mode = mode
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.axis = torch.linspace(0, 1, signal_length, device=device)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        def draw():
            return torch.rand((len(x), 1), device=x.device, generator=self.generator)

        chance = draw()
        # 背景对照也消耗相同随机数，确保与联合增强逐批使用同一掩码和背景幅值。
        noise = torch.randn(x.shape, device=x.device, generator=self.generator)
        noise = noise * (10 ** (-4 + 2 * draw()))
        if self.mode == "mixed":
            base = .065 * draw() + .07 * draw() * torch.exp(-self.axis * (2 + 10 * draw()))
            blurred = F.avg_pool1d(x.unsqueeze(1), 11, stride=1, padding=5).squeeze(1)
            profile = x + (blurred - x) * draw() + base
            level = 400 + 3600 * draw()
            counts = torch.poisson(profile * level, generator=self.generator) / level
            # 25% 原谱、25% 白噪声、20% 背景与展宽、30% 再叠加泊松计数噪声。
            out = torch.where(chance < .5, x + noise, torch.where(chance < .7, profile, counts))
        else:
            out = x
            if self.mode in {"background", "noise_background"}:
                out = out + .08 * (chance - .25).clamp_min(0)
            if self.mode in {"noise", "noise_background"}:
                out = out + noise
        out = out.clamp_min(0)
        out = out / out.amax(dim=1, keepdim=True).clamp_min(1.e-6)
        return torch.where(chance < .25, x, out)


def build_augment_from_config(
    augment_cfg: dict | None,
    *,
    signal_length: int,
    theta_min: float = 5.0,
    theta_max: float = 90.0,
) -> PXRDAugment | None:
    """从 YAML 的 data.augment 配置块构建训练增强，未启用时返回 None。"""
    cfg = dict(augment_cfg or {})
    if not bool(cfg.get("enabled", False)):
        return None
    lattice_cfg = dict(cfg.get("lattice_scale", {}))
    intensity_cfg = dict(cfg.get("intensity", {}))
    broaden_cfg = dict(cfg.get("broaden", {}))
    gamma_range = intensity_cfg.get("gamma_range", (0.7, 1.4))
    return PXRDAugment(
        signal_length=signal_length,
        theta_min=theta_min,
        theta_max=theta_max,
        lattice_scale_prob=float(lattice_cfg.get("prob", 0.7)),
        lattice_scale_delta=float(lattice_cfg.get("max_delta", 0.03)),
        intensity_prob=float(intensity_cfg.get("prob", 0.5)),
        gamma_range=(float(gamma_range[0]), float(gamma_range[1])),
        envelope_amp=float(intensity_cfg.get("envelope_amp", 0.25)),
        envelope_nodes=int(intensity_cfg.get("envelope_nodes", 8)),
        broaden_prob=float(broaden_cfg.get("prob", 0.3)),
        broaden_max_sigma=float(broaden_cfg.get("max_sigma", 5.0)),
    )


# =====================================================================
# 数据集类定义
# =====================================================================

TaskType = Literal["space_group", "crystal_system"]


class PXRDDataset(Dataset):
    """基于内存映射的 PXRD 数据集。

    通过 mmap（内存映射）方式加载 pxrd.npy 文件，
    这样可以处理 10GB 以上的大文件，而不需要将整个文件加载到内存中。
    每个样本的强度数据在读取时动态转换为 float32 类型（原始存储为 float16）。

    属性:
        task: 分类任务类型，"space_group"（230 类）或 "crystal_system"（7 类）
        num_classes: 分类类别数
        signal_length: 每条 PXRD 曲线的采样点数（固定为 10824）
    """

    def __init__(
        self,
        data_dir: str | Path,
        rows: np.ndarray | None = None,
        task: TaskType = "space_group",
        transform=None,
    ) -> None:
        """
        初始化 PXRD 数据集。

        参数:
            data_dir: 数据目录路径，应包含 pxrd.npy 和 labels.csv 文件
            rows: 要加载的样本行索引，None 表示加载所有有效样本
            task: 分类任务，"space_group" 或 "crystal_system"
            transform: 可选的数据变换函数，应用于每条 PXRD 曲线
        """
        data_dir = Path(data_dir)
        npy_path = data_dir / "pxrd.npy"
        csv_path = data_dir / "labels.csv"

        # 检查必要的文件是否存在
        if not npy_path.exists():
            raise FileNotFoundError(
                f"{npy_path} not found — run analysis/preprocess.py first."
            )
        if not csv_path.exists():
            raise FileNotFoundError(f"{csv_path} not found.")

        # 使用内存映射加载强度数据（只读模式，不占用大量内存）
        self._X: np.ndarray = np.load(npy_path, mmap_mode="r")
        labels = pd.read_csv(csv_path)
        if not labels["row"].is_unique:
            raise ValueError(f"{csv_path} contains duplicate row values.")
        self._labels: pd.DataFrame = labels.set_index("row", drop=False)

        label_rows = self._labels.index.to_numpy(dtype=np.int64)
        if len(label_rows) and (
            label_rows.min() < 0 or label_rows.max() >= self._X.shape[0]
        ):
            raise ValueError("label rows must be valid row indices into pxrd.npy.")

        # 验证任务类型
        if task not in ("space_group", "crystal_system"):
            raise ValueError(f"unknown task: {task!r}")
        self.task = task
        self.transform = transform

        # 过滤有效样本（crystal_system_id >= 0 表示有效样本）
        valid_mask = self._labels["crystal_system_id"] >= 0
        valid_rows = self._labels.loc[valid_mask, "row"].to_numpy(dtype=np.int64)
        if rows is None:
            rows = valid_rows
        else:
            rows = np.asarray(rows, dtype=np.int64)
            missing_rows = np.setdiff1d(rows, label_rows, assume_unique=False)
            if len(missing_rows):
                raise ValueError(f"unknown row values in split: {missing_rows[:10]}")
            rows = rows[self._labels.loc[rows, "crystal_system_id"].to_numpy() >= 0]
        self.rows = rows

        # 根据任务类型设置标签和类别数
        self._y = np.full(self._X.shape[0], -100, dtype=np.int64)
        if task == "space_group":
            # 空间群标签：范围 1-230，转换为 0-229 以便 PyTorch 处理
            self._y[label_rows] = (
                self._labels["space_group"].to_numpy() - 1
            ).astype(np.int64)
            self.num_classes = 230
        else:
            # 晶系标签：范围 0-6
            self._y[label_rows] = (
                self._labels["crystal_system_id"].to_numpy()
            ).astype(np.int64)
            self.num_classes = 7

    def __len__(self) -> int:
        """返回数据集中样本的数量。"""
        return len(self.rows)

    def __getitem__(self, idx: int):
        """获取指定索引的样本。

        参数:
            idx: 样本索引（相对于当前 Dataset 的索引）

        返回:
            元组 (x, y)：x 是 PXRD 强度曲线张量，y 是类别标签张量
        """
        row = int(self.rows[idx])
        # 从内存映射数组中读取数据，转换为 float32
        x = np.asarray(self._X[row], dtype=np.float32)
        x_t = torch.from_numpy(x)
        if self.transform is not None:
            x_t = self.transform(x_t)
        y_t = torch.tensor(int(self._y[row]), dtype=torch.long)
        return x_t, y_t

    @property
    def signal_length(self) -> int:
        """返回每条 PXRD 曲线的采样点数量。"""
        return int(self._X.shape[1])


def fixed_perturbed_validation(
    dataset: PXRDDataset, seed: int, theta_min: float = 5.0, theta_max: float = 90.0,
) -> TensorDataset:
    """只从干净验证行生成固定测量扰动，分块计算，避免每轮重复插值。"""
    if dataset.transform is not None:
        raise ValueError("Validation base must be unaugmented")
    rng = np.random.default_rng(seed)
    angles = two_theta_grid(dataset.signal_length, theta_min, theta_max)
    native = np.linspace(theta_min, theta_max, round((theta_max - theta_min) * 100) + 1)
    pos = np.linspace(0, 1, len(native))
    fixed = np.empty((len(dataset), dataset.signal_length), dtype=np.float32)
    targets = np.empty(len(dataset), dtype=np.int64)
    for start in range(0, len(dataset), 32):
        block = slice(start, min(start + 32, len(dataset)))
        xs, ys = zip(*(dataset[i] for i in range(block.start, block.stop)))
        raw = CubicSpline(angles, torch.stack(xs).numpy(), axis=1)(native).clip(min=0)
        center = rng.uniform(.2, .8, (len(xs), 1))
        background = .015 + .04 * np.exp(-8 * pos) + .035 * np.exp(-((pos - center) / .18) ** 2)
        counts = rng.poisson(1100 * (gaussian_filter1d(raw, 2., axis=1) + background))
        signal = CubicSpline(native, counts, axis=1)(angles).clip(min=0)
        fixed[block] = (signal / signal.max(axis=1, keepdims=True)).astype(np.float16)
        targets[block] = torch.stack(ys).numpy()
    return TensorDataset(torch.from_numpy(fixed), torch.from_numpy(targets))


# =====================================================================
# 数据划分工具
# =====================================================================

SplitName = Literal["train", "val", "test"]
SPLIT_TO_ID = {"train": 0, "val": 1, "test": 2}


def make_stratified_split(
    labels: pd.DataFrame,
    val_frac: float = 0.10,
    test_frac: float = 0.10,
    min_per_class: int = 10,
    random_state: int = 42,
) -> pd.DataFrame:
    """构建分层抽样的训练/验证/测试划分。

    分层抽样确保每个空间群在各划分中的比例与总体一致。
    对于样本数过少的空间群（少于 min_per_class），全部划入训练集，
    因为它们无法进行有效的分层划分。

    参数:
        labels: 包含 'row' 和 'space_group' 列的 DataFrame
        val_frac: 验证集比例（默认 10%）
        test_frac: 测试集比例（默认 10%）
        min_per_class: 每个空间群最少样本数，少于此数则全部划入训练集
        random_state: 随机种子，确保结果可复现

    返回:
        DataFrame，包含 'row', 'space_group', 'split', 'split_id' 列

    说明:
        - 晶系标签可通过对空间群分组隐式获得（因为晶系与空间群有固定对应关系）
        - 由于按空间群分层抽样，自动保证了晶系的分层比例一致
    """
    if not {"row", "space_group"}.issubset(labels.columns):
        raise ValueError("`labels` must contain 'row' and 'space_group' columns")
    if not 0.0 <= val_frac < 1.0:
        raise ValueError("val_frac must satisfy 0 <= val_frac < 1")
    if not 0.0 <= test_frac < 1.0:
        raise ValueError("test_frac must satisfy 0 <= test_frac < 1")
    if val_frac + test_frac >= 1.0:
        raise ValueError("val_frac + test_frac must be less than 1")
    if min_per_class < 2:
        raise ValueError("min_per_class must be at least 2 for stratified splitting")

    # 统计每个空间群的样本数
    counts = labels["space_group"].value_counts()
    # 找出样本数过少的空间群（不可分割）
    rare_sgs = counts[counts < min_per_class].index

    # 分离出不可分割的空间群（全部划入训练集）
    rare_mask = labels["space_group"].isin(rare_sgs)
    rare_df = labels.loc[rare_mask].copy()
    splittable_df = labels.loc[~rare_mask].copy()
    train_idx_rare = rare_df["row"].to_numpy()

    # 对可分割的空间群进行分层抽样
    if len(splittable_df) == 0:
        train_idx, val_idx, test_idx = train_idx_rare, np.array([]), np.array([])
    else:
        rows = splittable_df["row"].to_numpy()
        y = splittable_df["space_group"].to_numpy()
        rows_trainval = rows
        y_trainval = y
        rows_test = np.array([], dtype=rows.dtype)

        # 第一步：划分测试集
        if test_frac > 0.0:
            rows_trainval, rows_test, y_trainval, _ = train_test_split(
                rows, y,
                test_size=test_frac,
                stratify=y,
                random_state=random_state,
            )

        # 第二步：从剩余数据中划分验证集
        rows_train = rows_trainval
        rows_val = np.array([], dtype=rows.dtype)
        if val_frac > 0.0:
            rel_val_frac = val_frac / (1.0 - test_frac)
            rows_train, rows_val, _, _ = train_test_split(
                rows_trainval, y_trainval,
                test_size=rel_val_frac,
                stratify=y_trainval,
                random_state=random_state,
            )

        # 合并不可分割空间群的训练集索引
        train_idx = np.concatenate([train_idx_rare, rows_train])
        val_idx = rows_val
        test_idx = rows_test

    # 构建输出 DataFrame
    out = labels[["row", "space_group"]].copy()
    out["split"] = "train"
    out.loc[out["row"].isin(val_idx), "split"] = "val"
    out.loc[out["row"].isin(test_idx), "split"] = "test"
    out["split_id"] = out["split"].map(SPLIT_TO_ID).astype(np.int8)

    # 打乱顺序并按索引排序
    return out.sample(frac=1.0, random_state=random_state).sort_index()


def load_splits(splits_csv: str | Path) -> dict[str, np.ndarray]:
    """加载划分文件并返回各划分的样本索引。

    参数:
        splits_csv: 划分 CSV 文件路径（由 make_stratified_split 生成）

    返回:
        字典，键为划分名称（"train", "val", "test"），值为对应的样本行索引数组
    """
    df = pd.read_csv(splits_csv)
    required = {"row", "split"}
    if not required.issubset(df.columns):
        raise ValueError(f"{splits_csv} must contain columns: {sorted(required)}")
    if not df["row"].is_unique or df["row"].isna().any():
        raise ValueError(f"{splits_csv} contains repeated or missing row IDs")
    unknown = sorted(set(df["split"]) - set(SPLIT_TO_ID))
    if unknown:
        raise ValueError(f"{splits_csv} contains unknown split values: {unknown}")
    return {
        name: df.loc[df["split"] == name, "row"].to_numpy()
        for name in ("train", "val", "test")
    }


def class_counts_for_rows(
    labels_csv: str | Path,
    rows: np.ndarray,
    task: TaskType,
) -> np.ndarray:
    """统计指定样本行的类别数量。"""
    labels = pd.read_csv(labels_csv).set_index("row")
    selected = labels.loc[np.asarray(rows, dtype=np.int64)]

    if task == "space_group":
        return (selected["space_group"]
                .value_counts()
                .reindex(range(1, 231), fill_value=0)
                .to_numpy())
    if task == "crystal_system":
        return (selected["crystal_system_id"]
                .value_counts()
                .reindex(range(7), fill_value=0)
                .to_numpy())
    raise ValueError(f"unknown task: {task!r}")


def labels_for_rows(
    labels_csv: str | Path,
    rows: np.ndarray,
    task: TaskType,
) -> np.ndarray:
    """返回指定样本行的 0-based 分类标签。"""
    labels = pd.read_csv(labels_csv).set_index("row")
    selected = labels.loc[np.asarray(rows, dtype=np.int64)]

    if task == "space_group":
        return (selected["space_group"].to_numpy() - 1).astype(np.int64)
    if task == "crystal_system":
        return selected["crystal_system_id"].to_numpy().astype(np.int64)
    raise ValueError(f"unknown task: {task!r}")
