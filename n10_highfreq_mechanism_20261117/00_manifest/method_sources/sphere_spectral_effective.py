# -*- coding: utf-8 -*-
"""
sphere_spectral_effective.py

球面活性细丝：构象谱有效弯曲刚度和持久长度。

理论依据：
Joshi et al., Soft Matter 15, 94-101 (2019).
DOI: 10.1039/C8SM02202J
Supplementary Information S4, Eqs. S1-S3.

球面离散推广：
    H_ref = B/2 * psi.T @ G @ psi
    G = D.T @ diag(1/a) @ D
    A_n = v_n.T @ psi
    P_n = <A_n^2>

在固定模式区间，过原点拟合：
    P_n = slope / lambda_n
    B_eff = kBT / slope
    lp_eff = B_eff / kBT = 1/slope

重要：
1. 使用模式平均平方，不减去逐链长期平均弯曲形状。
2. 只移除每帧每条链的空间零模式，即共同朝向。
3. 全部后75%帧、全部链，不抽帧、不按构型删帧。
4. 同F但不同真实目录的运行全部保留。
5. 不修改原始数据，不修改缺陷检测器，不运行BD。
6. B_eff是构象谱定义的有效连续弯曲系数。
   单位：能量*长度。lp_eff单位：长度。
7. 本文献采用lp=B/kBT；不是2B/kBT的关联1/e长度约定。

输入：
    ROOT/F_*/bd.in
    ROOT/F_*/defect_out/defect_out-*.xyz

XYZ固定格式：
    第一行：记录数
    第二行：注释
    后续：type x y z

type=1按原始顺序，每MCHAIN个珠子一条链。
"""

from pathlib import Path
from datetime import datetime
import csv
import hashlib
import io
import json
import os
import re
import traceback

import numpy as np


# ==================== 用户设置 ====================

ROOT = Path(__file__).resolve().parent

# 也可指定固定路径：
# ROOT = Path(
#     r"E:\1\7.9.2025\3000\phi_0.7\number of defects"
#     r"\new\nchain10\again"
# )

MCHAIN = 30
DENSITY = 0.7
CENTER = np.array([0.0, 0.0, 0.0])

DISCARD_FRACTION = 0.25
N_BLOCKS = 10

# 固定的主谱拟合区间：非零模式1至6。
# 不是帧数，不是只使用前6个珠子。
# 所有28个模式仍完整输出。
FIT_MODES = (1, 2, 3, 4, 5, 6)

# 只是谱形诊断阈值，不据此删帧或修改B_eff。
MAX_RELATIVE_MODE_RESIDUAL = 0.50

MAKE_PLOTS = True

VERSION = "sphere_spectral_effective_v1.0"

# =================================================

NB = MCHAIN - 1
D = np.diff(np.eye(NB), axis=0)
FORCE_TOKEN = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"


def numeric(value):
    return float(value.replace("D", "e").replace("d", "e"))


def infer_nchain(path):
    for part in reversed(path.parts):
        match = re.search(r"nchain(\d+)", part, re.I)
        if match:
            return int(match.group(1))
    raise ValueError(
        "路径中找不到nchain10、nchain30、nchain50等标识。"
    )


def force_from_name(name):
    match = re.match(rf"F_({FORCE_TOKEN})(?:_|$)", name)
    return float(match.group(1)) if match else np.nan


def step_from_name(path):
    match = re.fullmatch(
        r"defect_out-(\d+)\.xyz", path.name, re.I
    )
    if not match:
        raise ValueError(f"无法识别时间步：{path.name}")
    return int(match.group(1))


def write_rows(path, rows):
    """UTF-8 BOM、制表符分隔、首行列名，可导入Origin。"""
    if not rows:
        return

    columns = list(dict.fromkeys(
        key for row in rows for key in row
    ))

    def fmt(value):
        if isinstance(value, (float, np.floating)):
            if not np.isfinite(value):
                return "nan"
            return f"{float(value):.15g}"
        return str(value).replace("\t", " ").replace("\n", " ")

    with Path(path).open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(columns)
        for row in rows:
            writer.writerow([
                fmt(row.get(key, np.nan)) for key in columns
            ])


def write_matrix(path, columns, matrix):
    with Path(path).open("w", encoding="utf-8-sig") as handle:
        np.savetxt(
            handle,
            np.asarray(matrix),
            delimiter="\t",
            fmt="%.15g",
            header="\t".join(columns),
            comments="",
        )


def strict_sd(values):
    """不挑选有效块：只要有未定义块，SD就写nan。"""
    values = np.asarray(values, dtype=float)
    if len(values) < 2 or not np.isfinite(values).all():
        return np.nan
    return float(np.std(values, ddof=1))


def collect_runs(root):
    """
    只按真实目录去重，不按F值去重。
    Windows junction/symlink解析到相同目录时只算一次。
    """
    groups = {}
    skipped = []

    for path in sorted(root.iterdir(), key=lambda x: x.name):
        if not path.name.startswith("F_") or not path.is_dir():
            continue

        resolved = path.resolve()

        if (
            "_failed" in path.name.lower()
            or "_failed" in resolved.name.lower()
        ):
            skipped.append(dict(
                entry=path.name,
                chosen="",
                reason="目录或链接目标含_failed",
            ))
            continue

        key = os.path.normcase(str(resolved))
        groups.setdefault(key, []).append(path)

    runs = []
    for entries in groups.values():
        entries.sort(key=lambda p: (
            0 if re.fullmatch(rf"F_{FORCE_TOKEN}", p.name) else 1,
            len(p.name),
            p.name,
        ))
        chosen = entries[0]
        runs.append(chosen)

        for other in entries[1:]:
            skipped.append(dict(
                entry=other.name,
                chosen=chosen.name,
                reason="同一真实目录的别名",
            ))

    runs.sort(key=lambda p: (
        force_from_name(p.name)
        if np.isfinite(force_from_name(p.name)) else np.inf,
        p.name,
    ))
    return runs, skipped


def read_parameters(run):
    """
    保留原源码的输入约定：
    最后一个bd/sphere命令作为生产阶段参数。
    只解析数值常数，不执行LAMMPS变量或include脚本。
    """
    path = run / "bd.in"
    if not path.is_file():
        raise FileNotFoundError(f"缺少：{path}")

    payload = path.read_bytes()
    tokens = [
        line.split("#", 1)[0].split()
        for line in payload.decode("utf-8-sig").splitlines()
    ]
    tokens = [row for row in tokens if row]

    def last(command):
        rows = [row for row in tokens if row[0] == command]
        if not rows:
            raise ValueError(f"bd.in缺少{command}")
        return rows[-1]

    if last("units")[1] != "lj":
        raise ValueError("本版本仅支持units lj。")

    if last("angle_style")[1] not in (
        "cosine", "cosine/kk", "cosine/omp"
    ):
        raise ValueError("需要angle_style cosine。")

    if last("bond_style")[1] not in (
        "fene", "fene/kk", "fene/omp"
    ):
        raise ValueError("本版本按FENE键长上限检查。")

    angles = [
        row for row in tokens
        if row[0] == "angle_coeff" and row[1] in ("1", "*")
    ]
    bonds = [
        row for row in tokens
        if row[0] == "bond_coeff" and row[1] in ("1", "*")
    ]
    fixes = [
        row for row in tokens
        if len(row) > 3 and row[0] == "fix"
        and (
            row[3] == "bd/sphere"
            or row[3].startswith("bd/sphere/")
        )
    ]

    if not angles or not bonds or not fixes:
        raise ValueError("bd.in缺少角势、键势或bd/sphere参数。")

    fix = fixes[-1]
    if "mchain" not in fix:
        raise ValueError("bd/sphere缺少mchain。")

    if numeric(fix[fix.index("mchain") + 1]) != MCHAIN:
        raise ValueError("bd.in的mchain与MCHAIN不一致。")

    p = dict(
        K_bare=numeric(angles[-1][2]),
        kBT=numeric(fix[5]),
        F=numeric(fix[6]),
        gamma=numeric(fix[4]),
        dt=numeric(last("timestep")[1]),
        bond_limit=numeric(bonds[-1][3]),
        F_folder=force_from_name(run.name),
        input_sha256=hashlib.sha256(payload).hexdigest(),
    )

    for key in ("K_bare", "kBT", "gamma", "dt", "bond_limit"):
        if not np.isfinite(p[key]) or p[key] <= 0:
            raise ValueError(f"{key}必须为正的有限数。")
    if not np.isfinite(p["F"]):
        raise ValueError("生产阶段F不是有限数。")

    p["F_label_ok"] = (
        int(np.isclose(
            p["F"], p["F_folder"], rtol=1e-8, atol=1e-12
        ))
        if np.isfinite(p["F_folder"]) else -1
    )
    return p


def read_xyz(path, nchain):
    payload = path.read_bytes()
    lines = payload.decode("utf-8-sig").splitlines()

    if len(lines) < 3:
        raise ValueError("XYZ不完整。")

    declared = int(lines[0].strip())
    data = np.loadtxt(
        io.StringIO("\n".join(lines[2:])),
        dtype=float,
        ndmin=2,
    )

    if (
        data.shape != (declared, 4)
        or not np.isfinite(data).all()
    ):
        raise ValueError(
            f"预期{declared}行4列type x y z，"
            f"实际{data.shape}或含非有限数。"
        )

    typ = data[:, 0]
    if np.any(typ < 1) or not np.equal(typ, np.rint(typ)).all():
        raise ValueError("第一列必须为正整数类型。")

    step = step_from_name(path)
    match = re.search(r"Timestep:\s*(-?\d+)", lines[1])
    if match and int(match.group(1)) != step:
        raise ValueError("表头时间步与文件名不一致。")

    beads = data[typ == 1, 1:4]
    expected = nchain * MCHAIN
    if len(beads) != expected:
        raise ValueError(
            f"type=1为{len(beads)}个，应为{expected}。"
        )

    # 不排序、不按距离重连；保持原始链内顺序。
    pos = beads.reshape(nchain, MCHAIN, 3)
    return pos, data, step, payload


def unit(vector):
    length = np.linalg.norm(vector, axis=-1)
    if (
        np.any(length <= 1e-12)
        or not np.isfinite(length).all()
    ):
        raise ValueError("存在零长度或未定义方向。")
    return vector / length[..., None]


def chain_geometry(pos, radius, K):
    """
    保留原程序的沿链球面内禀转角方法。

    psi在每条链上累积内禀转角。
    只减去该帧该链的空间平均角，去除共同朝向。
    不做时间去均值，不删除平均弯曲形状。
    """
    radial = pos - CENTER
    radii = np.linalg.norm(radial, axis=-1)
    normals = unit(radial)

    bonds = np.diff(pos, axis=1)
    lengths = np.linalg.norm(bonds, axis=-1)
    raw_tangent = unit(bonds)

    cross = np.cross(normals[:, :-1], normals[:, 1:])
    sine = np.linalg.norm(cross, axis=-1)
    cosine = np.sum(
        normals[:, :-1] * normals[:, 1:], axis=-1
    )

    if np.any(1.0 + cosine <= 1e-12):
        raise ValueError("相邻珠子近乎对跖，球面短弧不唯一。")

    great_circle_normal = unit(cross)
    arc = radius * np.arctan2(sine, cosine)

    incoming = np.cross(
        great_circle_normal[:, :-1], normals[:, 1:-1]
    )
    outgoing = np.cross(
        great_circle_normal[:, 1:], normals[:, 1:-1]
    )

    cos_turn = np.clip(
        np.sum(incoming * outgoing, axis=-1), -1.0, 1.0
    )
    sin_turn = np.sum(
        normals[:, 1:-1] * np.cross(incoming, outgoing),
        axis=-1,
    )
    turns = np.arctan2(sin_turn, cos_turn)

    psi = np.concatenate(
        [
            np.zeros((len(pos), 1)),
            np.cumsum(turns, axis=1),
        ],
        axis=1,
    )
    psi -= psi.mean(axis=1, keepdims=True)

    midpoint = np.cumsum(arc, axis=1) - 0.5 * arc
    spacing = np.diff(midpoint, axis=1)

    C1 = np.ones(NB)
    C2 = np.ones(NB)
    ell = np.zeros(NB)

    for separation in range(1, NB):
        delta = psi[:, separation:] - psi[:, :-separation]
        distance = (
            midpoint[:, separation:] - midpoint[:, :-separation]
        )
        C1[separation] = np.mean(np.cos(delta))
        C2[separation] = np.mean(np.cos(2.0 * delta))
        ell[separation] = distance.mean()

    raw_cos = np.clip(np.sum(
        raw_tangent[:, :-1] * raw_tangent[:, 1:], axis=-1
    ), -1.0, 1.0)
    energy = K * (1.0 - raw_cos)

    metrics = dict(
        a_mean=spacing.mean(),
        L_arc=np.mean(arc.sum(axis=1)),
        b_chord_mean=lengths.mean(),
        max_bond=lengths.max(),
        R_measured=radii.mean(),
        radial_rel_max=np.max(
            np.abs(radii / radii.mean() - 1.0)
        ),
        U_angle_per_chain=np.mean(energy.sum(axis=1)),
        large_turn_fraction=np.mean(np.abs(turns) > np.pi / 2),
        max_abs_turn_rad=np.max(np.abs(turns)),
    )

    # 每帧先对全部链平均，保留总二阶矩，不是时间协方差。
    moment = psi.T @ psi / len(pos)

    return (
        moment,
        spacing.mean(axis=0),
        np.mean(spacing**2, axis=0),
        C1, C2, ell, metrics,
    )


def defect_measurements(data):
    """保留原程序的缺陷计数和四缺陷配对测量。"""
    typ = data[:, 0].astype(int)
    result = dict(
        N_plus=int(np.sum(typ == 2)),
        N_minus=int(np.sum(typ == 3)),
        N_other=int(np.sum(typ >= 4)),
        N_total=int(np.sum(typ != 1)),
        is_four=0,
        alpha_deg=np.nan,
        beta_deg=np.nan,
        six_angle_mean_deg=np.nan,
    )

    if result["N_plus"] != 4 or result["N_total"] != 4:
        return result

    directions = unit(data[typ == 2, 1:4] - CENTER)
    angles = np.degrees(np.arccos(np.clip(
        directions @ directions.T, -1.0, 1.0
    )))

    pairings = [
        ((0, 1), (2, 3)),
        ((0, 2), (1, 3)),
        ((0, 3), (1, 2)),
    ]
    costs = [
        angles[i, j] + angles[k, l]
        for (i, j), (k, l) in pairings
    ]
    (i, j), (k, l) = pairings[int(np.argmin(costs))]

    result.update(
        is_four=1,
        alpha_deg=min(costs) / 2.0,
        six_angle_mean_deg=angles[np.triu_indices(4, 1)].mean(),
    )

    c1 = directions[i] + directions[j]
    c2 = directions[k] + directions[l]
    n1, n2 = np.linalg.norm(c1), np.linalg.norm(c2)

    if min(n1, n2) > 1e-12:
        result["beta_deg"] = np.degrees(np.arccos(np.clip(
            np.dot(c1, c2) / (n1 * n2), -1.0, 1.0
        )))
    return result


def build_modes(mean_spacing):
    """
    离散能量归一化：
        H = B/2 * psi.T @ G @ psi
        G = D.T @ diag(1/a) @ D

    不连接链首尾。
    对角化开链参考弯曲算子；剔除共同朝向的零模式。
    这是分析基底，不声称真实链端没有集体作用力。
    """
    a = np.asarray(mean_spacing, dtype=float)
    if a.shape != (NB - 1,) or np.any(a <= 0):
        raise ValueError("轮廓网格间距无效。")

    G = D.T @ ((1.0 / a)[:, None] * D)
    values, vectors = np.linalg.eigh(G)

    values = values[1:]
    vectors = vectors[:, 1:]

    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("非零模式特征值必须为正。")

    for mode in range(vectors.shape[1]):
        index = np.argmax(np.abs(vectors[:, mode]))
        if vectors[index, mode] < 0:
            vectors[:, mode] *= -1.0

    return values, vectors


def project_spectra(moments, vectors):
    """
    P[t,n] = v_n.T <psi psi.T>_chains,t v_n
           = <A_n^2>_chains,t
    """
    power = np.einsum(
        "ik,tij,jk->tk", vectors, moments, vectors,
        optimize=True,
    )

    scale = max(1.0, float(np.max(np.abs(power))))
    if np.min(power) < -1e-10 * scale:
        raise ValueError("谱中出现超出舍入误差的负二阶矩。")

    return np.maximum(power, 0.0)


def fit_spectrum(power, eigenvalues, kBT):
    """
    在固定FIT_MODES内进行无截距、未加权线性最小二乘：
        y = P_n
        x = 1/lambda_n
        y = slope*x

    主结果从平均谱拟合。
    不用逐帧B的平均代替平均谱拟合结果。
    """
    selected = np.array(FIT_MODES, dtype=int) - 1
    x = 1.0 / eigenvalues[selected]
    y = np.asarray(power)[selected]

    result = dict(
        B_eff=np.nan,
        lp_eff=np.nan,
        slope=np.nan,
        relative_RMSE=np.nan,
        max_relative_mode_residual=np.nan,
        fit_status="INVALID_SPECTRUM",
    )

    if not np.isfinite(y).all() or np.any(y < 0):
        return result

    # 仅识别数值上近乎完全无弯曲的情况，不筛掉较硬工况。
    if np.max(y) <= 1e-24:
        result["fit_status"] = "NO_RESOLVED_BENDING"
        return result

    slope = float(np.dot(x, y) / np.dot(x, x))
    if not np.isfinite(slope) or slope <= 0:
        return result

    prediction = slope * x
    relative = (y - prediction) / prediction

    relative_rmse = float(
        np.linalg.norm(y - prediction) / np.linalg.norm(y)
    )
    maximum = float(np.max(np.abs(relative)))

    result.update(
        B_eff=kBT / slope,
        lp_eff=1.0 / slope,
        slope=slope,
        relative_RMSE=relative_rmse,
        max_relative_mode_residual=maximum,
        fit_status=(
            "CHECK_SPECTRAL_SHAPE"
            if maximum > MAX_RELATIVE_MODE_RESIDUAL
            else "SPECTRAL_FIT"
        ),
    )
    return result


def self_tests():
    """
    自检只生成测试构象，不进行BD模拟，不读写生产轨迹。
    """
    R, K = 5.0, 30.0
    phi = np.arange(MCHAIN) * 0.10
    positions = R * np.column_stack((
        np.cos(phi), np.sin(phi), np.zeros(MCHAIN)
    ))[None, :, :] + CENTER

    moment, a, _, C1, C2, _, metrics = chain_geometry(
        positions, R, K
    )
    np.testing.assert_allclose(C1, 1.0, atol=1e-10)
    np.testing.assert_allclose(C2, 1.0, atol=1e-10)
    np.testing.assert_allclose(moment, 0.0, atol=1e-20)

    expected_energy = K * (MCHAIN - 2) * (1.0 - np.cos(0.10))
    np.testing.assert_allclose(
        metrics["U_angle_per_chain"], expected_energy,
        rtol=1e-10, atol=1e-10,
    )

    # 非均匀轮廓网格：已知参考协方差应恢复B和lp。
    grid = np.linspace(0.85, 1.05, NB - 1)
    eigenvalues, vectors = build_modes(grid)
    B_known, T = 24.0, 1.7

    expected_power = T / (B_known * eigenvalues)
    reference_moment = (
        vectors * expected_power
    ) @ vectors.T

    recovered = project_spectra(
        reference_moment[None, :, :], vectors
    )[0]
    fitted = fit_spectrum(recovered, eigenvalues, T)

    np.testing.assert_allclose(
        fitted["B_eff"], B_known, rtol=1e-9
    )
    np.testing.assert_allclose(
        fitted["lp_eff"], B_known / T, rtol=1e-9
    )

    # 从独立高斯转角实际生成离散谐性参考链，再检查谱标定。
    rng = np.random.default_rng(20261111)
    turns = rng.normal(size=(20000, NB - 1)) * np.sqrt(
        T * grid / B_known
    )
    psi = np.column_stack((
        np.zeros(len(turns)), np.cumsum(turns, axis=1)
    ))
    psi -= psi.mean(axis=1, keepdims=True)
    sampled_power = np.mean((psi @ vectors)**2, axis=0)
    sampled_fit = fit_spectrum(
        sampled_power, eigenvalues, T
    )

    if abs(sampled_fit["B_eff"] / B_known - 1.0) > 0.05:
        raise RuntimeError("合成参考链的谱刚度恢复误差超过5%。")

    # 持续弯曲形状必须保留，不能被时间去均值删掉。
    fixed_shape = np.linspace(-0.7, 0.7, NB)
    fixed_moment = np.outer(fixed_shape, fixed_shape)
    fixed_power = project_spectra(
        fixed_moment[None, :, :], vectors
    )[0]
    if np.sum(fixed_power) <= 0:
        raise RuntimeError("持续弯曲形状未被保留。")

    return [
        dict(test="great_circle_intrinsic_geometry", status="PASS"),
        dict(test="actual_cosine_energy", status="PASS"),
        dict(test="spectral_normalization", status="PASS"),
        dict(
            test="sampled_harmonic_reference_chain",
            status="PASS",
            expected_B=B_known,
            recovered_B=sampled_fit["B_eff"],
        ),
        dict(test="persistent_shape_retained", status="PASS"),
    ]


def frame_average(frames, key):
    return float(np.mean([row[key] for row in frames]))


def four_frame_average(frames, key):
    chosen = [row[key] for row in frames if row["is_four"]]
    return float(np.mean(chosen)) if chosen else np.nan


def plot_run(folder, eigenvalues, power, fit, name):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return

    figure, axis = plt.subplots(figsize=(6.8, 4.8))
    axis.loglog(
        eigenvalues, power, "o",
        markersize=4, label="Measured total shape spectrum",
    )
    indices = np.array(FIT_MODES) - 1

    if np.isfinite(fit["slope"]):
        axis.loglog(
            eigenvalues[indices],
            fit["slope"] / eigenvalues[indices],
            "-", linewidth=1.5, label="Fixed-range spectral fit",
        )

    axis.set_xlabel("Discrete bending eigenvalue [1/length]")
    axis.set_ylabel("Mean squared mode amplitude")
    axis.set_title(name)
    axis.legend()
    figure.tight_layout()
    figure.savefig(folder / "spectrum_fit.png", dpi=220)
    figure.savefig(folder / "spectrum_fit.svg")
    plt.close(figure)


def process_run(run, output, nchain, radius, log):
    p = read_parameters(run)
    folder = output / run.name
    folder.mkdir()

    write_rows(folder / "parameters.txt", [
        dict(parameter=key, value=value)
        for key, value in p.items()
    ])

    paths = sorted(
        (run / "defect_out").glob("defect_out-*.xyz"),
        key=step_from_name,
    )
    if not paths:
        raise ValueError("未找到defect_out-*.xyz。")

    steps_all = np.array(
        [step_from_name(path) for path in paths],
        dtype=np.int64,
    )
    if len(np.unique(steps_all)) != len(paths):
        raise ValueError("存在重复时间步。")

    discard = int(np.floor(DISCARD_FRACTION * len(paths)))
    kept = paths[discard:]
    count = len(kept)

    write_rows(folder / "frame_manifest.txt", [
        dict(
            index=i,
            timestep=int(step),
            keep=int(i >= discard),
            filename=path.name,
        )
        for i, (step, path) in enumerate(zip(steps_all, paths))
    ])

    log(
        f"{run.name}: 总帧{len(paths)}，"
        f"剔除{discard}，保留{count}；不抽样。"
    )

    if p["F_label_ok"] == 0:
        log("  警告：目录F与bd.in生产阶段F不一致，请核对。")

    # 7501帧、29键时约50MB；逐工况释放，不存所有珠子轨迹。
    moments = np.empty((count, NB, NB), dtype=float)
    C1_frames = np.empty((count, NB), dtype=float)
    C2_frames = np.empty((count, NB), dtype=float)
    ell_frames = np.empty((count, NB), dtype=float)
    spacing_sum = np.zeros(NB - 1)
    spacing_squared_sum = np.zeros(NB - 1)

    frames = []
    digest = hashlib.sha256()

    for i, path in enumerate(kept):
        try:
            pos, data, step, payload = read_xyz(path, nchain)
            (
                moment, spacing, spacing_squared,
                C1, C2, ell, metrics
            ) = chain_geometry(pos, radius, p["K_bare"])

            if metrics["max_bond"] >= p["bond_limit"] + 1e-6:
                raise ValueError("链内键长超过FENE上限。")

            defects = defect_measurements(data)

        except Exception as exc:
            raise ValueError(f"{path.name}: {exc}") from exc

        moments[i] = moment
        C1_frames[i] = C1
        C2_frames[i] = C2
        ell_frames[i] = ell
        spacing_sum += spacing
        spacing_squared_sum += spacing_squared

        digest.update(
            f"{step}:{len(payload)}\n".encode("ascii")
        )
        digest.update(payload)

        frames.append(dict(
            timestep=step,
            time=step * p["dt"],
            **metrics,
            **defects,
        ))

        if (i + 1) % 250 == 0 or i + 1 == count:
            log(f"  {i + 1}/{count}")

    mean_spacing = spacing_sum / count
    eigenvalues, vectors = build_modes(mean_spacing)
    spectrum_frames = project_spectra(moments, vectors)
    del moments

    mean_power = spectrum_frames.mean(axis=0)
    fit = fit_spectrum(mean_power, eigenvalues, p["kBT"])

    # 原始逐帧谱与逐帧构象估计。
    # 主结果仍然是mean_power的拟合，不是逐帧B的平均。
    for i, row in enumerate(frames):
        instant = fit_spectrum(
            spectrum_frames[i], eigenvalues, p["kBT"]
        )
        row["B_eff_frame"] = instant["B_eff"]
        row["lp_eff_frame"] = instant["lp_eff"]

    write_rows(folder / "frame_metrics.txt", frames)

    time_columns = np.array([
        [row["timestep"], row["time"]] for row in frames
    ])
    write_matrix(
        folder / "spectrum_by_frame.txt",
        ["timestep", "time"]
        + [f"P_mode_{mode}" for mode in range(1, NB)],
        np.column_stack((time_columns, spectrum_frames)),
    )

    write_matrix(
        folder / "mode_basis.txt",
        ["bond_index"]
        + [f"mode_{mode}" for mode in range(1, NB)],
        np.column_stack((np.arange(NB), vectors)),
    )

    groups = np.array_split(
        np.arange(count), min(N_BLOCKS, count)
    )
    block_rows = []
    block_powers = []
    block_spectrum_rows = []
    block_labels = np.zeros(count, dtype=int)

    for iblock, indices in enumerate(groups, start=1):
        block_labels[indices] = iblock
        power = spectrum_frames[indices].mean(axis=0)
        block_powers.append(power)
        block_fit = fit_spectrum(
            power, eigenvalues, p["kBT"]
        )
        subset = [frames[i] for i in indices]

        block_rows.append(dict(
            block=iblock,
            first_step=subset[0]["timestep"],
            last_step=subset[-1]["timestep"],
            n_frames=len(indices),
            B_eff=block_fit["B_eff"],
            lp_eff=block_fit["lp_eff"],
            N_plus_mean=frame_average(subset, "N_plus"),
            N_minus_mean=frame_average(subset, "N_minus"),
            P4=frame_average(subset, "is_four"),
            fit_status=block_fit["fit_status"],
        ))

        for j in range(NB - 1):
            block_spectrum_rows.append(dict(
                block=iblock,
                mode=j + 1,
                eigenvalue=eigenvalues[j],
                P_mean=power[j],
                n_frames=len(indices),
            ))

    write_rows(folder / "effective_by_block.txt", block_rows)
    write_rows(
        folder / "spectrum_by_block.txt",
        block_spectrum_rows,
    )

    block_power_sd = (
        np.std(block_powers, axis=0, ddof=1)
        if len(groups) > 1
        else np.full(NB - 1, np.nan)
    )

    spectral_rows = []
    for j in range(NB - 1):
        prediction = (
            fit["slope"] / eigenvalues[j]
            if np.isfinite(fit["slope"]) else np.nan
        )
        spectral_rows.append(dict(
            mode=j + 1,
            eigenvalue=eigenvalues[j],
            inverse_eigenvalue=1.0 / eigenvalues[j],
            P_mean=mean_power[j],
            P_SD_block_means=block_power_sd[j],
            P_fit=prediction,
            used_in_primary_fit=int(j + 1 in FIT_MODES),
            residual=mean_power[j] - prediction,
            n_frames=count,
            nchain=nchain,
        ))
    write_rows(folder / "spectrum_mean.txt", spectral_rows)

    spacing_var = np.maximum(
        spacing_squared_sum / count - mean_spacing**2, 0.0
    )
    mean_a = mean_spacing.mean()
    diagnostics = dict(
        method="total_shape_spectrum_zero_intercept_OLS",
        fit_modes=",".join(map(str, FIT_MODES)),
        **fit,
        spacing_relative_SD=np.sqrt(spacing_var.mean()) / mean_a,
        max_radial_rel_deviation=max(
            row["radial_rel_max"] for row in frames
        ),
        mean_large_turn_fraction=frame_average(
            frames, "large_turn_fraction"
        ),
        R_measured_mean=frame_average(frames, "R_measured"),
        mean_a=mean_a,
    )
    write_rows(folder / "fit_diagnostics.txt", [diagnostics])

    # 保留原程序的完整关联作为辅助核查，不再由它输出另一套主刚度。
    write_rows(folder / "correlations.txt", [
        dict(
            m=m,
            ell_mean=ell_frames[:, m].mean(),
            C1_PT=C1_frames[:, m].mean(),
            C2_PT=C2_frames[:, m].mean(),
            pairs_per_frame=nchain * (NB - m),
            n_frames=count,
        )
        for m in range(NB)
    ])

    # 保留谱缓存，后续核查和重新拟合无需再读XYZ。
    np.savez_compressed(
        folder / "spectrum_cache.npz",
        timestep=time_columns[:, 0].astype(np.int64),
        spectrum_by_frame=spectrum_frames,
        eigenvalues=eigenvalues,
        eigenvectors=vectors,
        mean_spacing=mean_spacing,
        block=block_labels,
        kBT=p["kBT"],
        fit_modes=np.array(FIT_MODES),
    )

    gaps = np.diff(steps_all)
    uniform_steps = int(
        len(gaps) < 2 or np.all(gaps == gaps[0])
    )
    notes = []
    if not uniform_steps:
        notes.append("时间步不均匀，当前采用等帧权重")
    if p["F_label_ok"] == 0:
        notes.append("目录F与输入F不一致")
    if diagnostics["max_radial_rel_deviation"] > 0.02:
        notes.append("存在较明显径向偏离，未删除相应帧")

    summary = dict(
        run=run.name,
        F=p["F"],
        nchain=nchain,
        R=radius,
        B_eff=fit["B_eff"],
        B_eff_SD_blocks=strict_sd([
            row["B_eff"] for row in block_rows
        ]),
        lp_eff=fit["lp_eff"],
        lp_eff_SD_blocks=strict_sd([
            row["lp_eff"] for row in block_rows
        ]),
        N_plus_mean=frame_average(frames, "N_plus"),
        N_minus_mean=frame_average(frames, "N_minus"),
        N_total_mean=frame_average(frames, "N_total"),
        P4=frame_average(frames, "is_four"),
        n_frames=count,
        fit_status=fit["fit_status"],
        fit_modes=",".join(map(str, FIT_MODES)),
        K_bare=p["K_bare"],
        kBT=p["kBT"],
        gamma=p["gamma"],
        dt=p["dt"],
        F_folder=p["F_folder"],
        F_label_ok=p["F_label_ok"],
        n_total=len(paths),
        n_discard=discard,
        first_step=frames[0]["timestep"],
        last_step=frames[-1]["timestep"],
        L_arc_mean=frame_average(frames, "L_arc"),
        U_angle_per_chain=frame_average(
            frames, "U_angle_per_chain"
        ),
        alpha_deg=four_frame_average(frames, "alpha_deg"),
        beta_deg=four_frame_average(frames, "beta_deg"),
        retained_xyz_sha256=digest.hexdigest(),
        input_sha256=p["input_sha256"],
        uniform_steps=uniform_steps,
        notes=" | ".join(notes),
    )

    write_rows(folder / "summary.txt", [summary])

    if MAKE_PLOTS:
        try:
            plot_run(folder, eigenvalues, mean_power, fit, run.name)
        except Exception:
            (folder / "plot_error.log").write_text(
                traceback.format_exc(), encoding="utf-8"
            )
            log("  作图失败；TXT计算结果已保存。")

    log(
        f"[完成] {run.name}: "
        f"B_eff={fit['B_eff']:.6g}, "
        f"lp_eff={fit['lp_eff']:.6g}, "
        f"{fit['fit_status']}"
    )
    return summary


PRIMARY_COLUMNS = (
    "run", "F", "nchain", "R",
    "B_eff", "B_eff_SD_blocks",
    "lp_eff", "lp_eff_SD_blocks",
    "N_plus_mean", "N_minus_mean",
    "N_total_mean", "P4", "n_frames", "fit_status",
)


def primary_table(rows):
    return [
        {key: row[key] for key in PRIMARY_COLUMNS}
        for row in rows
    ]


def plot_summary(rows, output):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return

    specifications = [
        ("F", "B_eff", "B_eff_SD_blocks",
         "Activity F", "B_eff [energy x length]", "B_eff_vs_F"),
        ("F", "lp_eff", "lp_eff_SD_blocks",
         "Activity F", "lp_eff [length]", "lp_eff_vs_F"),
        ("B_eff", "N_plus_mean", None,
         "B_eff [energy x length]", "Mean +1/2 defect count",
         "Nplus_vs_B_eff"),
        ("B_eff", "N_minus_mean", None,
         "B_eff [energy x length]", "Mean -1/2 defect count",
         "Nminus_vs_B_eff"),
    ]

    for xkey, ykey, error_key, xlabel, ylabel, name in specifications:
        valid = [
            row for row in rows
            if np.isfinite(row[xkey]) and np.isfinite(row[ykey])
        ]
        if not valid:
            continue

        x = np.array([row[xkey] for row in valid])
        y = np.array([row[ykey] for row in valid])
        figure, axis = plt.subplots(figsize=(6.8, 4.8))

        if error_key:
            error = np.array([row[error_key] for row in valid])
            axis.errorbar(
                x, y, yerr=error, fmt="o",
                markersize=4, capsize=3,
            )
        else:
            axis.plot(x, y, "o", markersize=4)

        # 不把同F的不同运行连接为一条假想连续轨迹。
        axis.set_xlabel(xlabel)
        axis.set_ylabel(ylabel)
        figure.tight_layout()
        figure.savefig(output / (name + ".png"), dpi=220)
        figure.savefig(output / (name + ".svg"))
        plt.close(figure)


METHODS = """
METHOD: SPHERICAL INTRINSIC TOTAL-SHAPE SPECTRUM

Reference:
Joshi A, Putzig E, Baskaran A, Hagan MF.
Soft Matter 15, 94-101 (2019).
DOI 10.1039/C8SM02202J.
Supplementary Information S4, Eqs. S1-S3.

本程序是该构象谱思路的球面离散推广，不是作者原始程序的逐行复现。

主定义：
H_ref = B/2 * psi.T G psi
G = D.T diag(1/a) D
P_n = <A_n^2>
P_n = slope/lambda_n
B_eff = kBT/slope
lp_eff = B_eff/kBT = 1/slope

B_eff为连续弯曲系数，单位能量*长度。
lp_eff沿用参考论文的B/kBT约定。
不要与二维理想链的2B/kBT关联1/e长度混用。

只去掉每帧每条链的空间零模式，不减逐链长期平均形状。
保留持续弯曲构型和构型转换。
主结果拟合全部保留帧的平均谱，不是逐帧B的平均。

固定FIT_MODES用于全部工况。
前6个模式是本版数值预设，不是文献给出的通用最优区间。
28个非零模式全部输出。
CHECK_SPECTRAL_SHAPE表示固定区间内偏离参考谱形较大。
它不会触发删帧、删点、换区间或强制单调。
谱形警告需结合spectrum_mean.txt和分块结果解释。

球面角沿逐珠短弧路径累计，不用远端最短路径替代沿链路径。
使用全窗口平均轮廓网格构造统一基底。
实际间距波动通过fit_diagnostics.txt记录。

时间规则：
按文件名时间步排序，剔除floor(0.25*N)个最早文件。
1001 -> 751；10001 -> 7501。
全部剩余帧和全部链参与，不按缺陷数或外观选择。
非均匀时间步时为等帧平均，日志明确标记。
舍弃25%不自动证明稳态。

误差：
B_eff_SD_blocks和lp_eff_SD_blocks是10个连续时间块结果的样本标准差。
不是独立重复模拟误差，也不是自动成立的置信区间。
主值来自全窗口平均谱，不等于块参数的算术平均。

数据：
spectrum_by_frame.txt是每帧全部链的模式平均平方。
spectrum_mean.txt提供全部模式、理论横轴1/lambda、拟合线和残差。
frame_metrics.txt内的B_eff_frame用于时间诊断，不用于求总体B。
spectrum_cache.npz用于后续不读取XYZ的复核。

目录：
同F不同真实目录全部保留。
同一真实目录的软链接/junction只处理一次。
完全相同的保留XYZ与物理参数在总表中标记duplicate_of。
有效主表排除这些精确重复，但不声称其他运行统计独立。

仅做后处理：
不改变BD，不改变绕圈数检测器，不合并或删除缺陷。
四缺陷配对量只在恰有4个+1/2且无其他标记时定义。
其他帧仍参与B_eff和缺陷数统计。

bd.in解析：
沿用原源码，最后一个bd/sphere命令视为生产阶段。
仅支持数值常数、units lj、angle_style cosine、FENE键。
不执行LAMMPS变量、include或复杂控制流。
"""


def main():
    if not ROOT.is_dir():
        raise FileNotFoundError(f"ROOT不存在：{ROOT}")

    if MCHAIN < 4 or DENSITY <= 0:
        raise ValueError("MCHAIN或DENSITY设置无效。")
    if not (0 <= DISCARD_FRACTION < 1) or N_BLOCKS < 1:
        raise ValueError("舍弃比例或时间块数无效。")

    if (
        len(FIT_MODES) < 3
        or len(set(FIT_MODES)) != len(FIT_MODES)
        or tuple(sorted(FIT_MODES)) != FIT_MODES
        or any(mode < 1 or mode >= NB for mode in FIT_MODES)
    ):
        raise ValueError(
            "FIT_MODES至少包含3个递增、无重复的有效非零模式。"
        )

    nchain = infer_nchain(ROOT)
    radius = np.sqrt(nchain * MCHAIN / (16.0 * DENSITY))

    # 自检失败则停止，不继续生产后处理。
    tests = self_tests()
    print("内置自检通过。", flush=True)

    runs, skipped = collect_runs(ROOT)
    if not runs:
        raise FileNotFoundError("ROOT下没有可处理的F_*目录。")

    output = ROOT / (
        "spectral_effective_"
        + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    output.mkdir()

    write_rows(output / "self_test_results.txt", tests)
    if skipped:
        write_rows(output / "skipped_entries.txt", skipped)

    (output / "README_METHODS.txt").write_text(
        METHODS, encoding="utf-8-sig"
    )

    source_path = Path(__file__)
    source_bytes = source_path.read_bytes()
    (output / "script_snapshot.py").write_bytes(source_bytes)

    settings = dict(
        version=VERSION,
        root=str(ROOT),
        nchain=nchain,
        MCHAIN=MCHAIN,
        density=DENSITY,
        center=CENTER.tolist(),
        radius=radius,
        discard_fraction=DISCARD_FRACTION,
        n_blocks=N_BLOCKS,
        fit_modes=list(FIT_MODES),
        fit_model="P_n = slope/lambda_n; zero intercept OLS",
        lp_convention="B_eff/kBT",
        source_sha256=hashlib.sha256(source_bytes).hexdigest(),
        numpy_version=np.__version__,
    )
    (output / "settings.json").write_text(
        json.dumps(settings, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    results = []
    unique = []
    audit = []
    seen = {}

    with (output / "processing.log").open(
        "w", encoding="utf-8"
    ) as logfile:

        def log(message):
            print(message, flush=True)
            logfile.write(message + "\n")
            logfile.flush()

        log(
            f"nchain={nchain}, R={radius:.8g}, "
            f"工况数={len(runs)}"
        )
        log(f"输出目录：{output}")

        for run in runs:
            try:
                row = process_run(
                    run, output, nchain, radius, log
                )

                signature = (
                    row["retained_xyz_sha256"],
                    nchain, MCHAIN, radius,
                    row["F"], row["K_bare"], row["kBT"],
                    row["gamma"], row["dt"],
                    tuple(CENTER), tuple(FIT_MODES),
                )
                row["duplicate_of"] = seen.get(signature, "")

                if not row["duplicate_of"]:
                    seen[signature] = run.name
                    unique.append(row)

                results.append(row)
                audit.append(dict(
                    run=run.name,
                    status="SUCCESS",
                    duplicate_of=row["duplicate_of"],
                    error="",
                ))

            except Exception as exc:
                log(f"[FAILED] {run.name}: {exc}")
                audit.append(dict(
                    run=run.name,
                    status="FAILED",
                    duplicate_of="",
                    error=str(exc),
                ))
                logfile.write(traceback.format_exc() + "\n")
                logfile.flush()

            # 每完成一个工况即更新，意外中断也保留已有结果。
            write_rows(output / "ALL_RUNS_summary.txt", results)
            write_rows(
                output / "effective_parameters_allF.txt",
                primary_table(unique),
            )
            write_rows(output / "RUN_AUDIT.txt", audit)

        if MAKE_PLOTS and unique:
            try:
                plot_summary(unique, output)
            except Exception:
                log("汇总作图失败；TXT结果不受影响。")
                logfile.write(traceback.format_exc() + "\n")

        log(
            f"完成：成功{len(results)}/{len(runs)}；"
            f"排除精确重复后{len(unique)}组。"
        )
        log(str(output))

    return output


if __name__ == "__main__":
    main()