"""生成合成样例数据，用于验证流水线可执行性。

**这些数字是合成的，不是真实实验结果。**
它们只用来回答一个问题：把仓库 clone 下来，脚本能不能跑完。
任何基于该样例的模型指标都没有物理意义。

用法::

    python scripts/make_synthetic_sample.py
    USSP_DATA_DIR=examples/raw python src/01_data_modeling.py

真实数据涉及课题组未发表内容，不随仓库分发，格式见 ``data/README.md``。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "examples" / "raw"

# (丸径 mm, 振幅 um, 时间 s, 丸数) —— 与真实实验的量级一致，数值本身是编的
CONDITIONS = [
    (3, 25, 90, 10),
    (3, 25, 120, 10),
    (3, 25, 180, 10),
    (3, 50, 120, 10),
    (3, 50, 180, 20),
    (4, 25, 120, 20),
    (4, 50, 120, 20),
    (4, 50, 240, 20),
]

DEPTHS = [0, 25, 50, 75, 100, 150, 200, 250, 300, 400, 500, 600, 800]

# 固定种子，保证任何人重跑得到同一份样例
RNG = np.random.default_rng(20261126)


def curve(depth: np.ndarray, h_surface: float, h_core: float, lam: float, p: float) -> np.ndarray:
    return h_core + (h_surface - h_core) * np.exp(-((depth / lam) ** p))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    z = np.array(DEPTHS, dtype=float)

    for diameter, amplitude, time_s, count in CONDITIONS:
        # 让工艺参数对曲线有微弱、可复现的影响（仅供演示，无物理依据）
        energy = amplitude * np.sqrt(time_s) * (diameter ** 0.5) / 100
        h_surface = 200 + 0.55 * energy + RNG.normal(0, 3)
        h_core = 158 + 0.08 * energy + RNG.normal(0, 2)
        lam = 70 + 0.9 * amplitude + 0.35 * time_s + RNG.normal(0, 8)
        p = 0.95 + RNG.normal(0, 0.05)

        base = curve(z, h_surface, h_core, lam, p)
        lines = [base + RNG.normal(0, 7.5, size=z.size) for _ in range(3)]

        name = f"d{diameter}_A{amplitude}_t{time_s}_n{count}.csv"
        lines_out = [
            "合成样例数据 — SYNTHETIC，非真实实验结果，仅用于验证流水线",
            f"工艺条件: 丸径={diameter}mm, 振幅={amplitude}um, 时间={time_s}s, 丸数={count}",
            "",
            "深度(μm),线1(HV),线2(HV),线3(HV)",
        ]
        for i, d in enumerate(DEPTHS):
            lines_out.append(
                f"{d},{lines[0][i]:.2f},{lines[1][i]:.2f},{lines[2][i]:.2f}"
            )
        (OUT / name).write_text("\n".join(lines_out) + "\n", encoding="utf-8-sig")
        print("wrote", name)

    print(f"\n{len(CONDITIONS)} 个合成条件已写入 {OUT}")


if __name__ == "__main__":
    main()
