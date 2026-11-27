本目录用于存放实验数据，但真实数据**不进入 Git**（见 `.gitignore`）。

## 放置位置

```
data/
└── raw/                     ← 每个工艺条件一个 CSV，文件名编码工艺参数
    ├── d3_A25_t90_n10.csv
    └── ...
```

脚本默认读取 `data/raw/`。若数据放在别处，设置环境变量即可，不需要改代码：

```bash
export USSP_DATA_DIR=/path/to/your/data     # Linux / macOS
$env:USSP_DATA_DIR="D:\lab\usp\data"        # Windows PowerShell
```

## 文件命名

参数顺序为 丸径(mm) / 振幅(μm) / 时间(s) / 丸数，两种写法都支持：

- `d3_A25_t120_n10.csv`（推荐）
- `任意前缀_3_25_120_10.csv`（兼容历史命名）

## 不想准备数据？

跑 `python scripts/make_synthetic_sample.py` 生成 `examples/raw/` 的合成样例，再用
`USSP_DATA_DIR=examples/raw` 运行 01 脚本，可验证环境与代码路径是否正常。

完整格式说明见 [`../docs/数据格式说明.md`](../docs/数据格式说明.md)。
