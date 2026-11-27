"""
重构后的超声喷丸小样本实验。

原则：
1. 原始测量只读，不覆盖旧结果；
2. 每条记录显式标记工艺条件、深度和重复测量；
3. 所有泛化评估按完整工艺条件留出（LOCO），避免曲线内数据泄漏；
4. 报告条件-深度均值上的指标，不把相关重复测量冒充独立样本；
5. 主动学习输出仅作为下一轮实验建议，不宣称未经验证的成本降幅。
"""

from __future__ import annotations

import csv
import json
import math
import re
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from config import DATA_DIR, ensure_out

warnings.filterwarnings("ignore")
SOURCE_DIR = DATA_DIR
OUT = ensure_out()

plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
    "Noto Sans CJK JP", "Arial Unicode MS", "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False


_PATTERN_NAMED = re.compile(r"d(\d+)_A(\d+)_t(\d+)_n(\d+)\.csv$")
_PATTERN_PLAIN = re.compile(r"_(\d+)_(\d+)_(\d+)_(\d+)\.csv$")


def parse_condition_from_name(path: Path) -> tuple[int, int, int, int]:
    """从文件名解析 (丸径, 振幅, 时间, 丸数)。

    兼容两种命名：

    - 具名式 ``..._d3_A25_t120_n10.csv``（推荐）
    - 纯数字式 ``..._3_25_120_10.csv``
    """
    for pattern in (_PATTERN_NAMED, _PATTERN_PLAIN):
        match = pattern.search(path.name)
        if match:
            return tuple(map(int, match.groups()))  # type: ignore[return-value]
    raise ValueError(
        f"无法从文件名解析工艺参数: {path.name}；"
        "请命名为 *_d<丸径>_A<振幅>_t<时间>_n<丸数>.csv"
    )


def read_raw_csv(path: Path) -> pd.DataFrame:
    """逐行读入原始硬度 CSV，并补齐参差不齐的行。

    设备导出的原始文件各行列数并不一致：首行标题无逗号（1 段）、元数据行
    含 4 段、空行为 0 段、数据行为「深度 + 3 条测量线」共 4 段。
    直接交给 ``pd.read_csv`` 时，pandas 会按首行推断字段数为 1，读到第二行
    立刻抛 ``ParserError: Expected 1 fields ... saw 4``。因此这里用 csv 模块
    逐行解析，再按最大列宽补空字段，交给下游按位置索引。
    """
    with path.open(encoding="utf-8-sig", newline="") as handle:
        parsed = [row for row in csv.reader(handle)]
    width = max((len(row) for row in parsed), default=0)
    padded = [row + [""] * (width - len(row)) for row in parsed]
    return pd.DataFrame(padded)


def load_long_data() -> pd.DataFrame:
    rows: list[dict] = []
    files = sorted(
        p
        for p in SOURCE_DIR.glob("*.csv")
        if "汇总" not in p.name and not p.name.startswith("processed")
    )
    if not files:
        raise FileNotFoundError(
            f"{SOURCE_DIR} 下没有找到工艺条件 CSV。"
            "请按 data/README.md 准备数据，或设置环境变量 USSP_DATA_DIR 指向数据目录。"
        )
    for path in files:
        diameter, amplitude, time_s, count = parse_condition_from_name(path)
        condition_id = f"d{diameter}_A{amplitude}_t{time_s}_n{count}"
        raw = read_raw_csv(path)
        measurement_block_started = False
        for row_idx in range(4, len(raw)):
            depth = pd.to_numeric(raw.iloc[row_idx, 0], errors="coerce")
            if pd.isna(depth):
                if measurement_block_started:
                    # 正常测量区后有空行和“斜率/深度”等汇总行；禁止继续向下误读。
                    break
                continue
            measurement_block_started = True
            for replicate in range(1, min(4, raw.shape[1])):
                hardness = pd.to_numeric(raw.iloc[row_idx, replicate], errors="coerce")
                if pd.isna(hardness):
                    continue
                rows.append(
                    {
                        "condition_id": condition_id,
                        "source_file": path.name,
                        "diameter_mm": diameter,
                        "amplitude_um": amplitude,
                        "time_s": time_s,
                        "shot_count": count,
                        "depth_um": float(depth),
                        "replicate_id": replicate,
                        "hardness_hv": float(hardness),
                    }
                )
    data = pd.DataFrame(rows).sort_values(
        ["condition_id", "depth_um", "replicate_id"]
    )
    if data.empty or not (data["depth_um"] == 0).any():
        raise RuntimeError("标准长表生成失败或未找到0 μm表面数据")
    return data.reset_index(drop=True)


def stretched_exp(depth, h_surface, h_core, lam, exponent):
    return h_core + (h_surface - h_core) * np.exp(
        -np.power(np.maximum(depth, 0) / lam, exponent)
    )


def effective_depth(depths, means, h_core, h_surface) -> tuple[float, bool]:
    threshold = h_core + 0.10 * max(h_surface - h_core, 0)
    order = np.argsort(depths)
    x, y = np.asarray(depths)[order], np.asarray(means)[order]
    below = np.where(y <= threshold)[0]
    if len(below) == 0:
        return float(x.max()), True
    i = int(below[0])
    if i == 0:
        return float(x[0]), False
    x0, x1, y0, y1 = x[i - 1], x[i], y[i - 1], y[i]
    if y1 == y0:
        return float(x1), False
    return float(x0 + (threshold - y0) * (x1 - x0) / (y1 - y0)), False


def summarize_conditions(long_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    mean_curve = (
        long_df.groupby(
            [
                "condition_id",
                "diameter_mm",
                "amplitude_um",
                "time_s",
                "shot_count",
                "depth_um",
            ],
            as_index=False,
        )
        .agg(
            hardness_mean_hv=("hardness_hv", "mean"),
            hardness_sd_hv=("hardness_hv", "std"),
            n_replicates=("hardness_hv", "size"),
        )
        .sort_values(["condition_id", "depth_um"])
    )
    summaries = []
    for condition_id, g in mean_curve.groupby("condition_id"):
        g = g.sort_values("depth_um")
        x = g["depth_um"].to_numpy(float)
        y = g["hardness_mean_hv"].to_numpy(float)
        surface = float(y[np.argmin(np.abs(x))])
        p0 = [surface, max(150.0, min(185.0, float(y[-1]))), 350.0, 1.0]
        try:
            params, _ = curve_fit(
                stretched_exp,
                x,
                y,
                p0=p0,
                bounds=([150, 140, 20, 0.30], [400, 200, 2500, 3.0]),
                maxfev=50000,
            )
            pred = stretched_exp(x, *params)
            fit_r2 = r2_score(y, pred)
        except Exception:
            params = [surface, np.nan, np.nan, np.nan]
            fit_r2 = np.nan
        h_surface, h_core, lam, exponent = map(float, params)
        eff_depth, censored = effective_depth(x, y, h_core, surface)
        x_auc = np.arange(0, 801, 10)
        y_auc = np.interp(x_auc, x, y)
        auc_0_800 = float(np.trapezoid(y_auc, x_auc))
        first = g.iloc[0]
        summaries.append(
            {
                "condition_id": condition_id,
                "diameter_mm": first["diameter_mm"],
                "amplitude_um": first["amplitude_um"],
                "time_s": first["time_s"],
                "shot_count": first["shot_count"],
                "surface_hardness_hv": surface,
                "surface_sd_hv": float(
                    long_df[
                        (long_df.condition_id == condition_id)
                        & (long_df.depth_um == 0)
                    ]["hardness_hv"].std()
                ),
                "auc_0_800_hv_um": auc_0_800,
                "effective_depth_um": eff_depth,
                "effective_depth_censored": censored,
                "fit_h_surface_hv": h_surface,
                "fit_h_core_hv": h_core,
                "fit_lambda_um": lam,
                "fit_exponent": exponent,
                "fit_r2": fit_r2,
            }
        )
    return mean_curve, pd.DataFrame(summaries).sort_values("condition_id")


PROCESS_COLS = ["diameter_mm", "amplitude_um", "time_s", "shot_count"]
ALL_X_COLS = PROCESS_COLS + ["depth_um"]


def physics_features(x: np.ndarray) -> np.ndarray:
    d, a, t, n, z = [x[:, i] for i in range(5)]
    process = np.column_stack(
        [
            d,
            a,
            t,
            n,
            d * a,
            d * t,
            a * t,
            d**3 * a**2,
        ]
    )
    basis = np.column_stack(
        [
            np.ones(len(x)),
            np.exp(-z / 100),
            np.exp(-z / 200),
            np.exp(-z / 400),
            np.exp(-z / 800),
            z,
        ]
    )
    interactions = np.einsum("ij,ik->ijk", basis[:, 1:5], process[:, :4]).reshape(
        len(x), -1
    )
    return np.column_stack([process, basis[:, 1:], interactions])


def pooled_depth_prediction(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    curve = train.groupby("depth_um", as_index=False)["hardness_mean_hv"].mean()
    return np.interp(
        test["depth_um"].to_numpy(float),
        curve["depth_um"].to_numpy(float),
        curve["hardness_mean_hv"].to_numpy(float),
    )


def project_monotone(depths: np.ndarray, preds: np.ndarray) -> np.ndarray:
    order = np.argsort(depths)
    iso = IsotonicRegression(increasing=False, out_of_bounds="clip")
    projected = np.empty_like(preds, dtype=float)
    projected[order] = iso.fit_transform(depths[order], preds[order])
    return projected


def evaluate_models(mean_curve: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    base_models = {
        "二阶岭回归": Pipeline(
            [
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                ("scale", StandardScaler()),
                ("model", Ridge(alpha=10.0)),
            ]
        ),
        "随机森林": RandomForestRegressor(
            n_estimators=500,
            max_depth=8,
            min_samples_leaf=3,
            max_features=0.8,
            random_state=42,
        ),
        "极端随机树": ExtraTreesRegressor(
            n_estimators=500,
            max_depth=10,
            min_samples_leaf=3,
            max_features=0.9,
            random_state=42,
        ),
    }
    prediction_rows = []
    groups = sorted(mean_curve["condition_id"].unique())
    for held_out in groups:
        train = mean_curve[mean_curve.condition_id != held_out].copy()
        test = mean_curve[mean_curve.condition_id == held_out].copy()
        y_train = train["hardness_mean_hv"].to_numpy(float)
        y_test = test["hardness_mean_hv"].to_numpy(float)
        fold_preds: dict[str, np.ndarray] = {
            "深度均值基线": pooled_depth_prediction(train, test)
        }
        for name, model in base_models.items():
            fitted = clone(model)
            fitted.fit(train[ALL_X_COLS], y_train)
            fold_preds[name] = fitted.predict(test[ALL_X_COLS])
        phy = Pipeline(
            [("scale", StandardScaler()), ("model", Ridge(alpha=20.0))]
        )
        phy.fit(physics_features(train[ALL_X_COLS].to_numpy(float)), y_train)
        raw_phy = phy.predict(physics_features(test[ALL_X_COLS].to_numpy(float)))
        fold_preds["物理基函数岭回归"] = raw_phy
        fold_preds["物理基函数+单调投影"] = project_monotone(
            test["depth_um"].to_numpy(float), raw_phy
        )
        for model_name, preds in fold_preds.items():
            for (_, row), pred in zip(test.iterrows(), preds):
                prediction_rows.append(
                    {
                        "model": model_name,
                        "held_out_condition": held_out,
                        "depth_um": row["depth_um"],
                        "actual_hv": row["hardness_mean_hv"],
                        "predicted_hv": float(pred),
                        "error_hv": float(pred - row["hardness_mean_hv"]),
                    }
                )
    predictions = pd.DataFrame(prediction_rows)
    metrics = []
    for model_name, g in predictions.groupby("model"):
        actual, pred = g["actual_hv"], g["predicted_hv"]
        condition_rmse = (
            g.assign(sq=(g.error_hv**2))
            .groupby("held_out_condition")["sq"]
            .mean()
            .pow(0.5)
        )
        metrics.append(
            {
                "model": model_name,
                "loco_r2": r2_score(actual, pred),
                "loco_rmse_hv": math.sqrt(mean_squared_error(actual, pred)),
                "loco_mae_hv": mean_absolute_error(actual, pred),
                "median_condition_rmse_hv": condition_rmse.median(),
                "worst_condition_rmse_hv": condition_rmse.max(),
                "n_conditions": g["held_out_condition"].nunique(),
                "n_condition_depth_points": len(g),
            }
        )
    return (
        pd.DataFrame(metrics).sort_values("loco_rmse_hv"),
        predictions.sort_values(["model", "held_out_condition", "depth_um"]),
    )


def make_active_learning_recommendations(
    summaries: pd.DataFrame, batch_size: int = 8
) -> pd.DataFrame:
    feature_cols = PROCESS_COLS
    targets = [
        "surface_hardness_hv",
        "auc_0_800_hv_um",
        "effective_depth_um",
    ]
    existing = summaries[feature_cols].to_numpy(float)
    # 小样本下GP对三维空间的细粒度排序不稳定，因此采用可审计的分层批次：
    # 先复核异常曲线，再用中心时间的2×2角点解耦丸径/振幅，最后补时间空白。
    design = [
        (3, 25, 240, 10, "质量复核", "240 s为高硬度边界且有效深度截尾，需确认重复性"),
        (3, 25, 150, 10, "质量复核", "150 s表面硬度异常偏低，需独立重复"),
        (2, 20, 120, 10, "正交扩展", "补齐低丸径×低振幅效应"),
        (2, 30, 120, 10, "正交扩展", "补齐低丸径×高振幅效应"),
        (4, 20, 120, 10, "正交扩展", "补齐高丸径×低振幅效应"),
        (4, 30, 120, 10, "正交扩展", "补齐高丸径×高振幅效应"),
        (3, 25, 60, 10, "时间补点", "填补20–90 s时间空白"),
        (3, 25, 210, 10, "时间补点", "填补180–240 s时间空白"),
    ][:batch_size]
    cand = np.asarray([row[:4] for row in design], dtype=float)
    scale_min = np.array([2, 20, 20, 5], dtype=float)
    scale_max = np.array([4, 30, 300, 20], dtype=float)
    existing_z = (existing - scale_min) / (scale_max - scale_min)
    cand_z = (cand - scale_min) / (scale_max - scale_min)

    pred_means, pred_stds = [], []
    for target in targets:
        kernel = ConstantKernel(1.0, (0.1, 10.0)) * Matern(
            length_scale=np.ones(4), length_scale_bounds=(0.1, 10), nu=1.5
        ) + WhiteKernel(noise_level=0.05, noise_level_bounds=(1e-4, 1.0))
        gp = Pipeline(
            [
                ("scale_x", StandardScaler()),
                (
                    "gp",
                    GaussianProcessRegressor(
                        kernel=kernel,
                        normalize_y=True,
                        n_restarts_optimizer=5,
                        random_state=42,
                    ),
                ),
            ]
        )
        gp.fit(summaries[feature_cols], summaries[target])
        mean, std = gp.predict(pd.DataFrame(cand, columns=feature_cols), return_std=True)
        pred_means.append(mean)
        pred_stds.append(std)
    means = np.column_stack(pred_means)
    stds = np.column_stack(pred_stds)
    uncertainty = np.mean(
        (stds - stds.min(axis=0))
        / np.maximum(stds.max(axis=0) - stds.min(axis=0), 1e-12),
        axis=1,
    )
    diversity_existing = np.min(
        np.linalg.norm(cand_z[:, None, :] - existing_z[None, :, :], axis=2), axis=1
    )
    diversity_existing /= max(diversity_existing.max(), 1e-12)
    objective = 0.5 * means[:, 0] + 0.5 * means[:, 1] / 800.0
    objective = (objective - objective.min()) / max(
        objective.max() - objective.min(), 1e-12
    )

    rows = []
    for i, design_row in enumerate(design):
        rank = i + 1
        d, a, t, n = cand[i]
        extrapolation = (
            t > summaries.time_s.max()
            or t < summaries.time_s.min()
            or not np.any(summaries.diameter_mm == d)
            or not np.any(summaries.amplitude_um == a)
        )
        rows.append(
            {
                "rank": rank,
                "recommendation_type": design_row[4],
                "reason": design_row[5],
                "diameter_mm": int(d),
                "amplitude_um": int(a),
                "time_s": int(t),
                "shot_count": int(n),
                "uncertainty_score": uncertainty[i],
                "diversity_score": diversity_existing[i],
                "exploration_objective_score": objective[i],
                "pred_surface_hv": means[i, 0],
                "pred_surface_sd_hv": stds[i, 0],
                "pred_auc_0_800_hv_um": means[i, 1],
                "pred_auc_sd": stds[i, 1],
                "pred_effective_depth_um": means[i, 2],
                "pred_effective_depth_sd_um": stds[i, 2],
                "is_extrapolation": extrapolation,
                "status": "待真实实验验证",
            }
        )
    rec = pd.DataFrame(rows)
    # Recompute a transparent static score for reporting.
    rec["reported_score"] = (
        0.55 * rec.uncertainty_score
        + 0.35 * rec.diversity_score
        + 0.10 * rec.exploration_objective_score
    )
    return rec


def plot_outputs(
    mean_curve: pd.DataFrame,
    metrics: pd.DataFrame,
    predictions: pd.DataFrame,
    recommendations: pd.DataFrame,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    ax = axes[0]
    for cid, g in mean_curve.groupby("condition_id"):
        ax.plot(g.depth_um, g.hardness_mean_hv, marker="o", alpha=0.75, label=cid)
    n_cond = mean_curve.condition_id.nunique()
    ax.set(title=f"{n_cond}组工艺条件的平均硬度梯度", xlabel="深度 (μm)", ylabel="硬度 (HV)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=6, ncol=2)
    ax = axes[1]
    order = metrics.sort_values("loco_rmse_hv")
    ax.barh(order.model, order.loco_rmse_hv, color="#3572A5")
    ax.set(title="整组工艺条件留出验证（越低越好）", xlabel="LOCO RMSE (HV)")
    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUT / "图1_数据与无泄漏模型对比.jpg", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close()

    best_name = metrics.iloc[0]["model"]
    best = predictions[predictions.model == best_name]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    axes[0].scatter(best.actual_hv, best.predicted_hv, alpha=0.75)
    lo = min(best.actual_hv.min(), best.predicted_hv.min())
    hi = max(best.actual_hv.max(), best.predicted_hv.max())
    axes[0].plot([lo, hi], [lo, hi], "r--")
    axes[0].set(
        title=f"最佳模型：{best_name}",
        xlabel="实测硬度 (HV)",
        ylabel="留出预测硬度 (HV)",
    )
    axes[0].grid(alpha=0.25)
    rec_plot = recommendations.sort_values("rank", ascending=False)
    labels = [
        f"{int(r['rank'])}. {r['diameter_mm']}-{r['amplitude_um']}-{r['time_s']}  {r['recommendation_type']}"
        for _, r in rec_plot.iterrows()
    ]
    color_map = {"质量复核": "#D97706", "正交扩展": "#2563EB", "时间补点": "#059669"}
    axes[1].barh(
        labels,
        rec_plot.reported_score,
        color=[color_map.get(x, "#64748B") for x in rec_plot.recommendation_type],
    )
    axes[1].set(
        title="下一轮分层实验建议",
        xlabel="综合参考分数（质量复核点不按分数排序）",
        ylabel="丸径-振幅-时间",
    )
    axes[1].grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUT / "图2_最佳模型与主动实验建议.jpg", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close()


def write_report(
    long_df: pd.DataFrame,
    mean_curve: pd.DataFrame,
    summaries: pd.DataFrame,
    metrics: pd.DataFrame,
    recommendations: pd.DataFrame,
) -> None:
    best = metrics.iloc[0]

    # 与旧版预处理表的核对是可选步骤：仓库不附带该文件，缺失时跳过
    legacy_path = SOURCE_DIR / "processed_data.csv"
    if legacy_path.exists():
        old_surface = pd.read_csv(legacy_path, encoding="utf-8-sig")[
            ["exp_id", "表面硬度_均值"]
        ]
        corrected = summaries[["condition_id", "surface_hardness_hv"]].copy()
        corrected["exp_id"] = corrected.condition_id.str.replace(
            r"^d(\d+)_A(\d+)_t(\d+)_n(\d+)$", r"\1_\2_\3_\4", regex=True
        )
        compare = old_surface.merge(corrected, on="exp_id", how="inner")
        if len(compare):
            shift = (
                compare.surface_hardness_hv - compare["表面硬度_均值"]
            ).abs().mean()
            shift_block = (
                "旧预处理的“表面硬度”实际错取 100 μm 行。"
                f"修正前后 {len(compare)} 组表面硬度平均绝对差为 **{shift:.2f} HV**。"
            )
        else:
            shift_block = "旧版预处理表的 `exp_id` 与当前条件编号无法对应，跳过该项核对。"
    else:
        shift_block = "未提供旧版预处理表 `processed_data.csv`，跳过该项核对。"

    text = f"""# 重构实验报告：无泄漏验证与主动实验建议

## 1. 本轮修复

- 不覆盖原始文件和旧实验输出。
- 通过深度值显式识别0 μm表面，而不是依赖固定行号。
- 建立 `condition_id / depth / replicate_id` 三层标识。
- 将重复测量保留为测量重复；模型评估使用条件-深度均值。
- 所有泛化指标使用完整工艺条件留一验证（LOCO）。
- 标准化和模型拟合均只使用每一折训练数据。

{shift_block}

## 2. 数据规模

- 独立工艺条件：{long_df.condition_id.nunique()}组
- 原始有效测量：{len(long_df)}条
- 条件-深度均值：{len(mean_curve)}个
- 深度范围：{long_df.depth_um.min():.0f}–{long_df.depth_um.max():.0f} μm
- 每个深度重复测量数：通常3次

机器学习泛化的有效独立样本量是工艺条件数，而不是原始测量条数。

## 3. 无泄漏模型结果

{metrics.to_markdown(index=False, floatfmt=".3f")}

当前最佳模型为 **{best['model']}**，整组工艺条件留出 RMSE =
**{best['loco_rmse_hv']:.2f} HV**，R² = **{best['loco_r2']:.3f}**。

这些指标回答的是“能否预测一组完全未参与训练的工艺条件”，与旧版随机拆分曲线点
得到的 R²≈0.88 不是同一难度的问题。若模型未优于深度均值基线，应诚实解释为：
现有{long_df.condition_id.nunique()}组工艺条件不足以学习稳定的多参数工艺效应。

## 4. 曲线物理拟合

使用有边界的拉伸指数模型：

`H(z)=H_core+(H_surface-H_core)*exp(-(z/lambda)^p)`

其中基体硬度约束在140–200 HV，避免旧三参数拟合出现约26 HV的非物理解。
参数表保存在 `数据_工艺条件汇总.csv`。有效硬化层深度在未达到阈值时标记为
截尾值，不再假装得到精确深度。

## 5. 下一轮主动实验

{recommendations.to_markdown(index=False, floatfmt=".3f")}

推荐分数由不确定性、与既有实验的空间距离、探索高硬度/高积分硬度的目标组成。
所有预测均标记为“待真实实验验证”。本轮不宣称能降低30%–50%实验量；该结论必须
通过真实闭环或历史数据回放与随机/均匀采样基线比较后才能成立。

## 6. 建议执行顺序

1. 优先执行排名靠前但彼此参数距离较大的3–4组实验。
2. 每组保留完整深度梯度和至少3次重复测量。
3. 新数据加入后，重新运行本脚本并比较LOCO误差与预测区间变化。
4. 当独立工艺条件达到约25–30组后，再评估小型神经网络；当前不使用大型深度网络作为主模型。

## 7. 结论边界

- 可确认：数据解析错误已修复，验证泄漏已消除。
- 可确认：现有数据可以稳定描述已测曲线的深度衰减。
- 尚不能确认：三维工艺空间中的最优参数、神经网络泛化能力、实验成本降幅。
- 后续主线：物理约束代理模型 + 可信不确定性 + 真实主动学习闭环。
"""
    (OUT / "重构实验报告.md").write_text(text, encoding="utf-8")


def main():
    long_df = load_long_data()
    mean_curve, summaries = summarize_conditions(long_df)
    metrics, predictions = evaluate_models(mean_curve)
    recommendations = make_active_learning_recommendations(summaries)

    long_df.to_csv(OUT / "数据_标准长表.csv", index=False, encoding="utf-8-sig")
    mean_curve.to_csv(
        OUT / "数据_条件深度均值.csv", index=False, encoding="utf-8-sig"
    )
    summaries.to_csv(
        OUT / "数据_工艺条件汇总.csv", index=False, encoding="utf-8-sig"
    )
    metrics.to_csv(OUT / "数据_无泄漏模型性能.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(
        OUT / "数据_LOCO逐点预测.csv", index=False, encoding="utf-8-sig"
    )
    recommendations.to_csv(
        OUT / "数据_下一轮实验推荐.csv", index=False, encoding="utf-8-sig"
    )
    plot_outputs(mean_curve, metrics, predictions, recommendations)
    write_report(long_df, mean_curve, summaries, metrics, recommendations)

    manifest = {
        "independent_conditions": int(long_df.condition_id.nunique()),
        "raw_measurements": int(len(long_df)),
        "condition_depth_points": int(len(mean_curve)),
        "best_model": str(metrics.iloc[0].model),
        "best_loco_rmse_hv": float(metrics.iloc[0].loco_rmse_hv),
        "best_loco_r2": float(metrics.iloc[0].loco_r2),
        "recommended_experiments": int(len(recommendations)),
    }
    (OUT / "运行摘要.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
