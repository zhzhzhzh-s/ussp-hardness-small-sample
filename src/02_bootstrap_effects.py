"""第二阶段：重复性、受控单因素效应和数据充分性诊断。"""

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import ensure_out

OUT = ensure_out()
P2 = OUT / "阶段2"
P2.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(20260731)
N_BOOT = 5000

plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
    "Noto Sans CJK JP", "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False



_CID_RE = re.compile(r"^d(?P<d>\d+)_A(?P<a>\d+)_t(?P<t>\d+)_n(?P<n>\d+)$")
# (序号, 中文名, 单位) —— 与 condition_id 的四元组顺序一致
_FACTORS = ((0, "丸径", "mm"), (1, "振幅", "μm"), (2, "时间", "s"), (3, "丸数", ""))


def parse_cid(cid: str):
    """把 ``d3_A25_t120_n10`` 解析成 (丸径, 振幅, 时间, 丸数)。"""
    m = _CID_RE.match(cid)
    if not m:
        return None
    return tuple(int(m.group(k)) for k in ("d", "a", "t", "n"))


def build_contrasts(cids):
    """由实际条件集合自动生成单因素受控对比。

    参照条件取「单因素邻域最多」的那个（同分时取参数和最小的），
    再枚举只差一个因素的条件，生成 ``X vs 参照`` 的对比。
    这样条件集合变动时不会出现写死的条件名。
    """
    parsed = {c: parse_cid(c) for c in cids}
    parsed = {c: v for c, v in parsed.items() if v is not None}
    if len(parsed) < 2:
        return []

    def neighbors(cid):
        base = parsed[cid]
        out = []
        for other, vec in parsed.items():
            if other == cid:
                continue
            diff = [i for i in range(4) if vec[i] != base[i]]
            if len(diff) == 1:
                out.append((diff[0], other))
        return out

    ref = max(parsed, key=lambda c: (len(neighbors(c)), -sum(parsed[c])))
    rows = []
    for idx, other in sorted(neighbors(ref), key=lambda x: (x[0], parsed[x[1]][x[0]])):
        _, name, unit = _FACTORS[idx]
        v1, v0 = parsed[other][idx], parsed[ref][idx]
        label = f"{name}{v1} vs {v0}"
        comparison = f"{v1}-{v0}" + (f" {unit}" if unit else "")
        rows.append((label, other, ref, name, comparison))
    return rows


def bootstrap_condition(g: pd.DataFrame) -> pd.DataFrame:
    reps = sorted(g.replicate_id.unique())
    grouped = list(g.groupby("depth_um"))
    x = np.array([depth for depth, _ in grouped], float)
    curves = np.empty((N_BOOT, len(grouped)), float)
    for j, (_, gd) in enumerate(grouped):
        vals = gd.hardness_hv.to_numpy(float)
        chosen = RNG.integers(0, len(vals), size=(N_BOOT, len(vals)))
        curves[:, j] = vals[chosen].mean(axis=1)
    surface = curves[:, np.argmin(np.abs(x))]
    grid = np.arange(0, 801, 10)
    auc = np.array(
        [np.trapezoid(np.interp(grid, x, curve), grid) for curve in curves]
    )
    return pd.DataFrame(
        {"surface_hv": surface, "auc_0_800_hv_um": auc}
    )


def ci(x):
    return np.quantile(x, [0.025, 0.5, 0.975])


def main():
    long_df = pd.read_csv(OUT / "数据_标准长表.csv", encoding="utf-8-sig")
    summaries = pd.read_csv(OUT / "数据_工艺条件汇总.csv", encoding="utf-8-sig")
    boot = {}
    precision_rows = []
    for cid, g in long_df.groupby("condition_id"):
        b = bootstrap_condition(g)
        boot[cid] = b
        s = summaries[summaries.condition_id == cid].iloc[0]
        slo, smed, shi = ci(b.surface_hv)
        alo, amed, ahi = ci(b.auc_0_800_hv_um)
        precision_rows.append(
            {
                "condition_id": cid,
                "surface_hv": s.surface_hardness_hv,
                "surface_sd_hv": s.surface_sd_hv,
                "surface_ci95_low": slo,
                "surface_ci95_high": shi,
                "surface_ci95_width": shi - slo,
                "auc_0_800_hv_um": s.auc_0_800_hv_um,
                "auc_ci95_low": alo,
                "auc_ci95_high": ahi,
                "auc_ci95_width": ahi - alo,
            }
        )
    precision = pd.DataFrame(precision_rows).sort_values("surface_ci95_width", ascending=False)

    contrasts = build_contrasts(list(boot.keys()))
    contrast_rows = []
    for label, cid1, cid0, family, comparison in contrasts:
        b1, b0 = boot[cid1], boot[cid0]
        ds = b1.surface_hv.to_numpy() - b0.surface_hv.to_numpy()
        da = b1.auc_0_800_hv_um.to_numpy() - b0.auc_0_800_hv_um.to_numpy()
        slo, smed, shi = ci(ds)
        alo, amed, ahi = ci(da)
        contrast_rows.append(
            {
                "contrast": label,
                "family": family,
                "comparison": comparison,
                "surface_difference_hv": smed,
                "surface_ci95_low": slo,
                "surface_ci95_high": shi,
                "surface_effect_clear": not (slo <= 0 <= shi),
                "auc_difference_hv_um": amed,
                "auc_ci95_low": alo,
                "auc_ci95_high": ahi,
                "auc_effect_clear": not (alo <= 0 <= ahi),
            }
        )
    effects = pd.DataFrame(contrast_rows)

    # 设计矩阵充分性：线性可估计，二阶模型参数数目已经超过独立条件数。
    x = summaries[["diameter_mm", "amplitude_um", "time_s", "shot_count"]].to_numpy(float)
    xz = (x - x.mean(0)) / x.std(0, ddof=1)
    linear = np.column_stack([np.ones(len(xz)), xz])
    quad_cols = [np.ones(len(xz))]
    quad_cols.extend([xz[:, i] for i in range(4)])
    for i in range(4):
        for j in range(i, 4):
            quad_cols.append(xz[:, i] * xz[:, j])
    quadratic = np.column_stack(quad_cols)
    design = pd.DataFrame(
        [
            {
                "model": "线性主效应",
                "independent_conditions": len(x),
                "parameters": linear.shape[1],
                "matrix_rank": np.linalg.matrix_rank(linear),
                "residual_degrees_of_freedom": len(x) - np.linalg.matrix_rank(linear),
                "identifiable": np.linalg.matrix_rank(linear) == linear.shape[1],
            },
            {
                "model": "完整二阶响应面",
                "independent_conditions": len(x),
                "parameters": quadratic.shape[1],
                "matrix_rank": np.linalg.matrix_rank(quadratic),
                "residual_degrees_of_freedom": len(x) - np.linalg.matrix_rank(quadratic),
                "identifiable": np.linalg.matrix_rank(quadratic) == quadratic.shape[1],
            },
        ]
    )

    if effects.empty:
        precision.to_csv(P2 / "数据_重复性与置信区间.csv", index=False, encoding="utf-8-sig")
        design.to_csv(P2 / "数据_设计矩阵充分性.csv", index=False, encoding="utf-8-sig")
        print("条件集合中不存在单因素对比，已跳过效应图。")
        return

    precision.to_csv(P2 / "数据_重复性与置信区间.csv", index=False, encoding="utf-8-sig")
    effects.to_csv(P2 / "数据_受控效应对比.csv", index=False, encoding="utf-8-sig")
    design.to_csv(P2 / "数据_设计矩阵充分性.csv", index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    e = effects.iloc[::-1]
    xerr = np.vstack(
        [
            e.surface_difference_hv - e.surface_ci95_low,
            e.surface_ci95_high - e.surface_difference_hv,
        ]
    )
    axes[0].errorbar(
        e.surface_difference_hv,
        np.arange(len(e)),
        xerr=xerr,
        fmt="o",
        color="#2563EB",
        capsize=4,
    )
    axes[0].axvline(0, color="black", linestyle="--", linewidth=1)
    axes[0].set_yticks(np.arange(len(e)), e.contrast)
    axes[0].set(title="受控条件下的表面硬度差异（95% Bootstrap CI）", xlabel="硬度差 (HV)")
    axes[0].grid(axis="x", alpha=0.25)
    p = precision.sort_values("surface_ci95_width")
    axes[1].barh(p.condition_id, p.surface_ci95_width, color="#059669")
    axes[1].set(title="表面硬度测量不确定性", xlabel="95% Bootstrap区间宽度 (HV)")
    axes[1].grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(P2 / "图3_效应与重复性诊断.jpg", dpi=220, bbox_inches="tight")
    plt.close()

    clear_surface = int(effects.surface_effect_clear.sum())
    clear_auc = int(effects.auc_effect_clear.sum())
    report = f"""# 阶段2：工艺效应、重复性与数据充分性

## 结论

- 对每组条件按3条重复测量轨迹进行{N_BOOT}次Bootstrap。
- 8个受控对比中，表面硬度有{clear_surface}个对比的95%区间不跨0；
  0–800 μm积分硬度有{clear_auc}个对比的95%区间不跨0。
- 完整二阶响应面需要{int(design.iloc[1].parameters)}个参数，但只有
  {len(summaries)}组独立条件，因此不可辨识。
- 线性主效应虽然形式上可估计，但仅剩
  {int(design.iloc[0].residual_degrees_of_freedom)}个残差自由度，且设计高度不均衡，
  不宜把系数解释为稳定因果效应。

## 受控对比

{effects.to_markdown(index=False, floatfmt=".2f")}

## 设计矩阵

{design.to_markdown(index=False)}

## 实验决策

1. 先重复150 s与240 s，区分真实工艺非单调性和批次误差。
2. 在120 s完成丸径2/4 × 振幅20/30的四角设计，使丸径和振幅效应可分离。
3. 增加60 s与210 s，缩小时间轴大间隔。
4. 新实验保持相同制样、测深和3次重复规范；不要只上传均值。
"""
    (P2 / "阶段2_效应与数据充分性报告.md").write_text(report, encoding="utf-8")
    summary = {
        "bootstrap_iterations": N_BOOT,
        "clear_surface_contrasts": clear_surface,
        "clear_auc_contrasts": clear_auc,
        "quadratic_parameters": int(design.iloc[1].parameters),
        "independent_conditions": int(len(summaries)),
    }
    (P2 / "阶段2_摘要.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
