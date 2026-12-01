# 后量子 TLS 通信延迟预测正式实验

## 使用方法

已测试 Python 3.12.14、Linux x86-64。Windows 建议使用 Python 3.12（64 位），普通 CPU 即可，不需要 GPU、OpenSSL 或实际网络设备。

Windows PowerShell（在解压的目录中执行）：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_study.py
.\.venv\Scripts\python.exe make_figures.py
```

Linux/macOS：

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_study.py
.venv/bin/python make_figures.py
```

安装后可离线执行。正式实验的嵌套交叉验证耗时长于预实验。结果在 `results/` 目录中重新生成。图表默认使用可用的中文字体；若系统没有中文字体，可安装 Noto Sans CJK SC 或使用 Windows 的 Microsoft YaHei 字体。

## 数据及引用

Dubetskyy, V.; Cano, M.-D. A Systems-Level Performance Study of Post-Quantum TLS with ML-KEM and ML-DSA in Modern OpenSSL. Information 2026, 17(11), 1098. DOI: https://doi.org/10.3390/info17111098

原始数据版本为 https://github.com/trustlabupct/pqc-tls-openssl-benchmarks/tree/v1.0.0 的 `results/S1_network_grid_720_profiles.csv`，本包中 `data/network_grid.csv` 为未修改的副本，CC BY 4.0。许可见 `data/SOURCE_LICENSE.txt`。实验单位为 720 个配置级 p95 TTFB 测量值（60 个网络条件组，每组 12 条），原研究每配置 1000 次请求。本文为公开数据的二次分析，并未重新执行网络测量。

## 实验设置

- 输入为 MTU、RTT、丢包率、硬件、OpenSSL 版本和 TLS 类型，目标为 p95_ms；其他已测输出不作为输入。
- 基线：训练集目标中位数、线性回归。另比较二次岭回归、随机森林、MLP，并设置二次岭回归去掉 TLS 类型的消融对照。
- 实验一：三次五折分组交叉验证（随机种子 7、42、2026）。训练与测试的网络条件三元组不交叉。
- 实验二：按丢包率完整留出（5 折）；实验三：按 RTT 完整留出（4 折）。两种外层留出均在训练数据中按同类参数水平进行内层验证。
- 采用嵌套交叉验证选参数。所有特征标准化、类别编码、目标缩放均在每次对应训练中拟合。随机森林和 MLP 固定模型初始化种子 42。每次外层预测用于 MAE、RMSE、R² 的计算。
- 这些结果仅支持公开测量覆盖的配置与内部验证条件，不构成其他硬件或生产网络的外部验证。性能预测与密码学安全强度评价属于不同研究问题。

## 文件

- `run_study.py`：完整模型训练、验证与记录程序。
- `make_figures.py`：根据结果 CSV 重建论文图表。
- `requirements.txt`：依赖版本。
- `results/metrics.csv`：每次协议的模型汇总指标。
- `results/summary.csv`：三次分组验证均值/样本标准差及留出验证结果。
- `results/folds.csv`：外层每折选定参数和误差。
- `results/predictions.csv`：逐行样本的折外预测。
- `results/by_tls.csv`、`by_loss.csv`：分类误差统计。
- `results/observed_delay.csv`：各丢包率的实测时延分位数中位数。
- `results/physical_sensitivity.csv`：原始预测与非负裁剪后的 MAE 及负预测数量。
- `results/metadata.json`：环境、种子和数据 SHA-256。
