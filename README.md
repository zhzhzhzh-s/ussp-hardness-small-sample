# ussp-hardness-small-sample

> 小样本表面强化工艺建模的**可信性评估**：为什么基线不可超越，以及 physics-informed 的出路。

超声喷丸（Ultrasonic Shot Peening, USP）能在金属表面制造梯度纳米结构，但「工艺参数 → 硬度梯度」的定量关联一直是难题。本项目用**真实小样本实验数据**（11 组独立工艺条件），不追求一个漂亮的 R²，而是系统回答一个更诚实的问题：

**在只有十几组数据时，机器学习到底能告诉我们什么、不能告诉我们什么？**

## 核心发现（负面结果 + 方法论）

| 结论 | 证据 |
|---|---|
| **基线不可超越** | 深度均值基线 LOCO R² = 0.881，打平随机森林（0.874）与极端随机树（0.879），说明硬度随深度衰减的共性规律已占绝大部分可解释方差 |
| **工艺参数信号被样本量淹没** | 丸径/振幅/时间/丸数四个旋钮，在 LOCO 下无稳定跨条件预测能力 |
| **二阶响应面不可辨识** | 完整二阶模型需 15 参数，设计矩阵秩仅 9，11 组条件不足以估计 |
| **朴素主动学习被证伪** | 300 次历史回放对照，不确定性选点未显著优于随机 |

这些不是失败，是**可引用的方法论结论**——材料信息学领域普遍存在的「随机拆点高估泛化」问题，本仓库给出了一个诚实的反例。

## 方法论纪律（本仓库的价值核心）

1. **LOCO 验证**：按完整工艺条件留一（Leave-One-Condition-Out），杜绝同一条件不同深度的数据泄漏。
2. **显式基线**：任何 ML 模型必须与「深度均值基线」对比，否则 R² 无意义。
3. **可辨识性诊断**：建模前先算设计矩阵的秩，参数数 > 独立条件数即宣告不可辨识。
4. **历史回放证伪**：主动学习策略必须通过离线回放 + 随机对照，否则不宣称成本节省。
5. **物理约束拟合**：硬度-深度曲线用有边界的拉伸指数拟合，防止非物理解。

## 目录结构

```
ussp-hardness-small-sample/
├── src/
│   ├── config.py                # 路径配置（环境变量可覆盖）
│   ├── 01_data_modeling.py      # 数据解析 → LOCO 评估 → 主动学习建议
│   ├── 02_bootstrap_effects.py  # 重复性 / 受控效应 / 可辨识性诊断
│   └── 03_history_replay.py     # 主动学习历史回放 + 随机对照
├── scripts/
│   └── make_synthetic_sample.py # 生成合成样例，验证流水线可执行
├── examples/raw/                # 合成样例数据（SYNTHETIC，非真实测量）
├── figures/                     # 关键结果图
├── data/                        # 真实数据放置处（不入库）
├── docs/数据格式说明.md
└── requirements.txt
```

## 快速开始

```bash
git clone https://github.com/zhzhzhzh-s/ussp-hardness-small-sample.git
cd ussp-hardness-small-sample
pip install -r requirements.txt
```

### 没有真实数据，先验证环境

```bash
python scripts/make_synthetic_sample.py

# Linux / macOS
USSP_DATA_DIR=examples/raw python src/01_data_modeling.py
# Windows PowerShell
$env:USSP_DATA_DIR="examples/raw"; python src/01_data_modeling.py
```

这一步只确认代码路径通畅。样例是合成数据，跑出来的任何指标**没有物理意义**。

### 用真实数据

把每个工艺条件存成 `data/raw/d3_A25_t90_n10.csv`（命名与列结构见 [`docs/数据格式说明.md`](docs/数据格式说明.md)），然后：

```bash
python src/01_data_modeling.py     # 出 图1/图2、模型指标、推荐实验
python src/02_bootstrap_effects.py # 出 图3、重复性与可辨识性诊断
python src/03_history_replay.py    # 出 图4、主动学习回放对照
```

结果写入 `outputs/`。数据在别处时用 `USSP_DATA_DIR` 指定，不需要改代码。

## 结果图

| 文件 | 内容 |
|---|---|
| `figures/01_数据与模型对比.jpg` | 11 组硬度梯度曲线 + 各模型 LOCO RMSE 排行 |
| `figures/02_效应与重复性.jpg` | Bootstrap 重复性、受控单因素效应、设计矩阵充分性 |
| `figures/03_历史回放闭环.jpg` | 主动学习 vs 随机选点的 RMSE 收敛轨迹 |
| `figures/04_下一轮实验建议.jpg` | 分层实验推荐（质量复核 / 时间补点 / 正交扩展） |

## 数据说明

实验数据涉及课题组未发表内容，**不进入本仓库**。仓库只提供方法论、代码与合成样例。真实数据放在 `data/raw/`，已被 `.gitignore` 排除。

## 技术栈

Python 3.9+ / numpy · pandas · scikit-learn · scipy · matplotlib · tabulate

## 下一步（roadmap）

- [ ] 物理先验升级：从「exp 基函数」升级为 **Taylor 位错硬化 + Hall-Petch 晶粒细化** 的三层加工硬化模型
- [ ] 覆盖率 C 与能量密度 E 作为降维物理量（4 旋钮 → 2 物理量，缓解不可辨识）
- [ ] 高斯过程先验均值 = 物理模型，残差由 GP 自动学习（physics-informed GP）
- [ ] 主动学习与物理先验的联合对照：物理先验是否让选点更快收敛

## 背景

北京科技大学材料科学与工程专业本科科研训练项目（2026）。

## License

MIT
