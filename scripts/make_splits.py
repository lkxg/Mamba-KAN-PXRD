"""生成分层划分，或用 --deduplicate-from splits/splits.csv 清理现有划分。"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import SPLIT_TO_ID, make_stratified_split


def deduplicate(labels: pd.DataFrame, previous: pd.DataFrame, spectra: np.ndarray):
    if not labels.id.is_unique or labels.id.isna().any():
        raise ValueError("SIMPOD COD IDs must be unique and nonempty")
    if not labels.row.between(0, len(spectra) - 1).all() or not labels.space_group.between(1, 230).all():
        raise ValueError("Invalid SIMPOD row or space group")
    rows = labels[['row', 'id', 'space_group']].merge(
        previous[['row', 'space_group', 'split']], on=['row', 'space_group'], validate='one_to_one',
    )
    if not labels.row.is_unique or len(rows) != len(labels) or len(rows) != len(previous):
        raise ValueError("Input split must cover each valid row once with the correct label")
    if not rows.split.isin(SPLIT_TO_ID).all():
        raise ValueError("Unknown split in original partition")
    rows['split_id'] = rows.split.map(SPLIT_TO_ID)
    rows['sha256'] = [hashlib.sha256(spectra[i]).hexdigest() for i in rows.row]
    # 不把已用于训练的谱移入验证或测试集；同一划分内保留最小原行号。
    rows = rows.sort_values(['split_id', 'row'])
    groups = rows.groupby('sha256', sort=False)
    conflicts = groups.space_group.transform('nunique') > 1
    remove = conflicts | rows.sha256.duplicated()
    kept = rows.loc[~remove].sort_values('row')
    excluded = rows.loc[remove].copy()
    excluded['reason'] = np.where(conflicts[remove], 'conflicting_labels', 'duplicate')
    excluded['kept_row'] = excluded.sha256.map(kept.set_index('sha256').row).astype('Int64')
    audit = {
        'input_rows': len(rows), 'unique_input_spectra': rows.sha256.nunique(),
        'conflict_groups': rows.loc[conflicts, 'sha256'].nunique(),
        'conflict_rows': int(conflicts.sum()), 'duplicate_rows': int((remove & ~conflicts).sum()),
        'kept_rows': len(kept), 'counts': kept.split.value_counts().to_dict(),
        'space_groups': kept.groupby('split').space_group.nunique().to_dict(),
    }
    for stage, frame in [('before', rows), ('after', kept)]:
        parts = {name: set(frame.loc[frame.split == name, 'sha256']) for name in SPLIT_TO_ID}
        audit[f'shared_hashes_{stage}'] = {
            f'{a}_{b}': len(parts[a] & parts[b]) for a, b in combinations(SPLIT_TO_ID, 2)
        }
    if not kept.sha256.is_unique or any(audit['shared_hashes_after'].values()):
        raise RuntimeError('Duplicate spectra remain after cleaning')
    return kept[['row', 'space_group', 'split', 'split_id']], excluded, audit


def main():
    """主函数：生成分层抽样划分。"""
    # ---------- 命令行参数解析 ----------
    ap = argparse.ArgumentParser(description="构建训练/验证/测试划分")
    ap.add_argument("--labels", default="dataset/labels.csv",
                    help="标签 CSV 文件路径")
    ap.add_argument("--out", type=Path, help="输出 CSV 路径，去重默认写入 splits/simpod_dedup.csv")
    ap.add_argument("--deduplicate-from", type=Path, help="保留已有划分归属，按实际输入谱全局去重")
    ap.add_argument("--val-frac", type=float, default=0.10,
                    help="验证集比例（默认 10%%）")
    ap.add_argument("--test-frac", type=float, default=0.10,
                    help="测试集比例（默认 10%%）")
    ap.add_argument("--min-per-class", type=int, default=10,
                    help="每个空间群最少样本数，少于此数的空间群全部划入训练集")
    ap.add_argument("--seed", type=int, default=42,
                    help="随机种子，用于保证结果可复现")
    args = ap.parse_args()

    # ---------- 加载标签数据 ----------
    labels = pd.read_csv(args.labels)
    # 只保留有效的晶系分类（crystal_system_id >= 0）
    labels = labels[labels["crystal_system_id"] >= 0].reset_index(drop=True)
    print(f"Loaded {len(labels):,} valid rows from {args.labels}")

    if args.deduplicate_from:
        out = args.out or Path("splits/simpod_dedup.csv")
        if out.resolve() == args.deduplicate_from.resolve():
            ap.error("去重结果不能覆盖原划分")
        spectra = np.load(Path(args.labels).with_name("pxrd.npy"), mmap_mode="r")
        splits, excluded, audit = deduplicate(labels, pd.read_csv(args.deduplicate_from), spectra)
    else:
        out = args.out or Path("splits/splits.csv")
        splits = make_stratified_split(
            labels, val_frac=args.val_frac, test_frac=args.test_frac,
            min_per_class=args.min_per_class, random_state=args.seed,
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    splits.to_csv(out, index=False)
    if args.deduplicate_from:
        excluded.to_csv(out.with_name(f"{out.stem}_excluded.csv"), index=False)
        audit["source_split_sha256"] = hashlib.sha256(args.deduplicate_from.read_bytes()).hexdigest()
        audit["split_sha256"] = hashlib.sha256(out.read_bytes()).hexdigest()
        report = json.dumps(audit, indent=2)
        out.with_name(f"{out.stem}_audit.json").write_text(report + "\n", encoding="utf-8")
        print(report)
    print(f"Wrote {out}\n")

    # ---------- 打印划分统计信息 ----------
    print("Split summary:")
    print(splits["split"].value_counts())
    print()
    for s in ("train", "val", "test"):
        sub = splits[splits["split"] == s]
        n_sgs = sub["space_group"].nunique()
        print(f"  {s:5s}: {len(sub):>7,} samples,  {n_sgs}/230 SGs covered")


if __name__ == "__main__":
    main()
