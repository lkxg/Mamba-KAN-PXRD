"""从 RRUFF 的 XY_RAW.zip 和 DIF.zip 构建独立的实测 PXRD 测试集。"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.coordinates import CU_KA, q_grid, two_theta_grid


ROOT = PROJECT_ROOT / "dataset" / "rruff"
GRID = two_theta_grid(10824)
ENDPOINT_TOLERANCE = 0.01
SYSTEMS = ("Triclinic", "Monoclinic", "Orthorhombic", "Tetragonal", "Trigonal", "Hexagonal", "Cubic")
POWDER_DESCRIPTIONS = {
    "powder",
    "powder x-ray",
    "powder using cu radiation",
    "powder, cell parameters are from single crystal",
    "powder, refined as 2m1 polytype",
    "powder in gandolfi mode",
    "powder, using gandolfi mode",
}


def index_files(archive: ZipFile) -> dict[str, str]:
    files = {}
    for filename in archive.namelist():
        if filename.endswith(".txt"):
            sample_id = filename.split("__")[1]
            if sample_id in files:
                raise ValueError(f"Duplicate sample ID in {archive.filename}: {sample_id}")
            files[sample_id] = filename
    return files


def check_source(record: dict, header: dict) -> str | None:
    description = record["diffraction_description"].casefold()
    if "calculat" in description:
        return "calculated_profile"
    if not description.startswith("powder"):
        return "not_confirmed_powder"
    if re.search(r"\b(mo|co)[ -]radiation", description):
        return "non_cu_radiation"
    if description not in POWDER_DESCRIPTIONS:
        return "mixed_or_ambiguous_powder"
    if re.search(r"mixt|mixed|intergrow|contamin|impurit", record["description"], re.I):
        return "possible_mixture"
    if "x-ray diffraction" not in record["status"].casefold():
        return "unconfirmed_identification"
    if header.get("FILETYPE") != "RAW Powder Diffraction Profile":
        return "unexpected_profile_type"
    if record["rruff_id"] != record["id"].split("-")[0]:
        return "xy_id_conflict"
    if not record["dif_file"]:
        return "no_matching_dif"
    if record["mineral"] != record["dif_file"].split("__")[0]:
        return "mineral_name_conflict"
    return None


def read_reference(record: dict, text: str) -> str | None:
    import gemmi

    symbol = re.search(r"SPACE GROUP:[ \t]*([^\r\n\\]+)", text)
    if not symbol:
        return "missing_space_group"
    record["space_group_symbol"] = symbol[1].strip()
    name = record["space_group_symbol"].replace("_", "")
    # P 21/b 1 1 和 P 1 1 21/b 都是第 14 号空间群的非标准轴设置。
    group = gemmi.SpaceGroup(14) if name == "P21/b" else gemmi.find_spacegroup_by_name(name)
    if group is None:
        return "unresolved_space_group"
    record["space_group"] = group.number
    system = group.crystal_system_str().capitalize()
    record["crystal_system"] = system
    record["crystal_system_id"] = SYSTEMS.index(system)
    cell = re.search(r"crystal system:\s*(\w+)", record["cell_parameters"], re.I)
    # RRUFF 也用 hexagonal 表示三方晶体的六方晶胞。
    if cell and cell[1].capitalize() != system and not (cell[1].lower() == "hexagonal" and system == "Trigonal"):
        return "crystal_system_conflict"

    intro = " ".join(text.splitlines()[:3])
    ids = set(re.findall(r"\b[RXD]\d{6}\b", intro))
    if ids and ids != {record["rruff_id"]}:
        return "dif_id_conflict"
    if "powder pattern" not in intro.lower():
        return "no_powder_reference"
    wavelength = re.search(r"X-RAY WAVELENGTH:[ \t]*([\d.]+)", text)
    if not wavelength:
        return "missing_dif_wavelength"
    # DIF 的波长属于参考谱，不能覆盖 XY 中明确给出的其他辐射源。
    record["dif_wavelength_angstrom"] = float(wavelength[1])
    if not 1.540 <= record["dif_wavelength_angstrom"] <= 1.545:
        return "non_cu_reference"
    return None


def read_pattern(record: dict, body: bytes) -> np.ndarray:
    # 部分文件的首个有效角度前有三行无角度的序号。
    body = body.strip().replace(b"\r\n", b"\n").removeprefix(b"., 1\n., 2\n., 3\n")
    try:
        theta, intensity = np.loadtxt(io.BytesIO(body.replace(b",", b" ")), ndmin=2).T
    except ValueError as exc:
        raise ValueError("malformed_xy") from exc
    if len(theta) < 2 or not np.isfinite(theta).all() or not np.isfinite(intensity).all():
        raise ValueError("invalid_values")
    record.update(points=len(theta), theta_min=theta.min(), theta_max=theta.max())
    step = np.diff(theta)
    if step.min() < 0:
        raise ValueError("non_increasing_angles")
    record["duplicate_points_merged"] = int(np.count_nonzero(step == 0))
    if record["duplicate_points_merged"]:
        theta, first, counts = np.unique(theta, return_index=True, return_counts=True)
        intensity = np.add.reduceat(intensity, first) / counts
    if theta[0] > GRID[0] + ENDPOINT_TOLERANCE or theta[-1] < GRID[-1] - ENDPOINT_TOLERANCE:
        raise ValueError("incomplete_angle_range")
    if step.max() > 0.05 + 1e-8:
        raise ValueError("large_angle_gap")
    record["edge_filled_points"] = int(np.count_nonzero((GRID < theta[0]) | (GRID > theta[-1])))
    if intensity.min() < 0 or intensity.max() == intensity.min():
        raise ValueError("invalid_intensity")
    spline = CubicSpline(theta, intensity, extrapolate=False)
    # 只截断样条在低计数处的负过冲，不用外推补齐端点。
    signal = spline(GRID.clip(theta[0], theta[-1])).clip(min=0.0)
    if signal.max() == signal.min():
        raise ValueError("invalid_intensity")
    return (signal / signal.max()).astype(np.float16)


def main(input_dir: Path) -> None:
    accepted, excluded, patterns = [], [], []
    seen = {}
    with ZipFile(input_dir / "XY_RAW.zip") as xy, ZipFile(input_dir / "DIF.zip") as dif:
        raw_files, references = index_files(xy), index_files(dif)
        dif_total = sum(not f.is_dir() for f in dif.infolist())
        for sample_id, filename in sorted(raw_files.items()):
            data = xy.read(filename)
            head, _, body = data.partition(b"##FILETYPE=")
            filetype, _, body = body.partition(b"\n")
            header = dict(re.findall(r"^##([^=\r\n]+)=([^\r\n]*)", head.decode(errors="replace"), re.M))
            header["FILETYPE"] = filetype.decode().strip()
            record = {
                "id": sample_id, "rruff_id": header.get("RRUFFID"),
                "mineral": filename.split("__")[0], "xy_file": filename,
                "dif_file": references.get(sample_id),
                "diffraction_description": header.get("DIFFRACTION SAMPLE DESCRIPTION", ""),
                "description": header.get("DESCRIPTION", ""), "status": header.get("STATUS", ""),
                "cell_parameters": header.get("CELL PARAMETERS", ""),
            }
            reason = check_source(record, header)
            if not reason:
                reason = read_reference(record, dif.read(record["dif_file"]).decode(errors="replace"))
            if not reason:
                try:
                    pattern = read_pattern(record, body)
                except ValueError as exc:
                    reason = str(exc)
            if reason:
                excluded.append({"reason": reason, **record})
                continue
            digest = hashlib.sha256(pattern.tobytes()).hexdigest()
            if digest in seen:
                other = seen[digest]
                if other["space_group"] != record["space_group"]:
                    raise ValueError(f"Conflicting labels for identical patterns: {other['id']}, {sample_id}")
                excluded.append({"reason": "duplicate_pattern", "duplicate_of": other["id"], **record})
                continue
            seen[digest] = record
            accepted.append({"row": len(patterns), **record, "pattern_sha256": digest})
            patterns.append(pattern)

    metadata = pd.DataFrame(accepted)
    labels = metadata[["row", "id", "space_group", "crystal_system", "crystal_system_id"]]
    counts = labels.space_group.value_counts().sort_index()
    source_hashes = {}
    for name in ("DIF.zip", "XY_RAW.zip"):
        with (input_dir / name).open("rb") as source:
            source_hashes[name] = hashlib.file_digest(source, "sha256").hexdigest()
    q_min, q_max = q_grid(2)
    stats = {
        "source_sha256": source_hashes,
        "gemmi_version": version("gemmi"),
        "scipy_version": version("scipy"),
        "grid": "uniform_Q",
        "q_range_inv_angstrom": [float(q_min), float(q_max)],
        "grid_wavelength_angstrom": CU_KA,
        "interpolation": "CubicSpline on raw 2theta, not-a-knot, edge hold, negative overshoot clipped",
        "xy_total": len(raw_files), "dif_total": dif_total, "dif_txt": len(references),
        "matched_ids": len(raw_files.keys() & references.keys()),
        "retained": len(accepted), "excluded": len(excluded),
        "exclusions_by_first_reason": dict(Counter(row["reason"] for row in excluded)),
        "two_theta_degrees": [float(GRID[0]), float(GRID[-1])], "points": len(GRID),
        "endpoint_tolerance_degrees": ENDPOINT_TOLERANCE,
        "patterns_with_edge_fill": int((metadata.edge_filled_points > 0).sum()),
        "patterns_with_duplicate_angles_averaged": int((metadata.duplicate_points_merged > 0).sum()),
        "mineral_names": int(metadata.mineral.nunique()),
        "space_groups": len(counts),
        "singleton_space_groups": int((counts == 1).sum()),
        "samples_per_space_group": counts.to_dict(),
        "crystal_systems": labels.groupby("crystal_system").space_group.agg(
            samples="size", space_groups="nunique").to_dict("index"),
    }
    out = ROOT / "processed"
    out.mkdir(exist_ok=True)
    np.save(out / "pxrd.npy", np.stack(patterns))
    labels.to_csv(out / "labels.csv", index=False)
    metadata.to_csv(out / "metadata.csv", index=False)
    pd.DataFrame(excluded).to_csv(out / "excluded.csv", index=False)
    (out / "statistics.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(
        f"原始谱 {stats['xy_total']} 条，排除 {stats['excluded']} 条，保留 {stats['retained']} 条，"
        f"覆盖 {stats['space_groups']}/230 个空间群、{len(stats['crystal_systems'])} 个晶系。\n"
        f"保留谱中，{stats['patterns_with_edge_fill']} 条补齐端点，"
        f"{stats['patterns_with_duplicate_angles_averaged']} 条合并了重复角度。\n输出目录：{out}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""运行：在项目根目录执行 python scripts/preprocess_rruff.py
依赖：NumPy、SciPy、pandas、Gemmi，版本见 requirements.txt。
输入：默认读取 dataset/ 下的 XY_RAW.zip 和 DIF.zip，无需解压，不使用 RRUFF.db。

处理流程：
  1. 配对：按文件名中的完整样本编号（如 R080016-1）关联 XY 实测记录和 DIF 参考结构，
     核对样本编号、矿物名称和粉末衍射来源。只有 XY 文件提供输入强度。
  2. 筛选：RAW 文件也可能包含计算谱。依据测量说明和鉴定状态排除计算谱、疑似混相、
     未经 X 射线衍射鉴定及明确使用 Mo 或 Co 辐射的记录。DIF 波长须在 1.540–1.545 Å，
     这是参考谱筛选条件，不代表已独立核实每条实测谱的仪器波长。
  3. 标注：用 Gemmi 将 DIF 空间群符号转换为国际编号 1–230，按 SIMPOD 顺序编码晶系 0–6。
     排除标签缺失、无法解析或晶系冲突的样本，允许三方晶系采用六方晶胞表示。
  4. 清洗：排除非有限值、角度倒退或相邻角度间隔超过 0.05° 的谱线。相同角度的强度取均值。
     每端最多允许缺 {ENDPOINT_TOLERANCE}°，用最近端点的强度补齐，超过容差则排除。
  5. 对齐：在 2θ = {GRID[0]:g}°–{GRID[-1]:g}° 内取 {len(GRID):,} 个等 Q 点（Q ∝ sin θ），反算各点 2θ。
     对原始强度按实测 2θ 做三次样条插值，截断负过冲；不扣背景、不平滑，不按 DIF 波长移峰。
     排除原始负值或恒定信号，每条谱除以自身最大值，转为 float16 后按 SHA-256 去重。
     完全相同的谱线若标签冲突则停止处理。

输出：重新运行会更新 dataset/rruff/processed/ 中的五个文件。
  pxrd.npy 和 labels.csv 通过 row 对齐；metadata.csv 记录来源、端点补齐和重复角度合并情况。
  excluded.csv 每条仅记首个排除原因；statistics.json 保存源文件校验值、筛选统计及类别分布。""",
    )
    parser.add_argument("--input-dir", type=Path, default=ROOT.parent, help="原始 ZIP 所在目录")
    main(parser.parse_args().input_dir)
