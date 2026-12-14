# 下一次踩镲敲击时间预测

给出连续 16 个敲击间隔（毫秒），预测距离下一次起音还要等多久。用 Groove MIDI Dataset 的演奏时间离线评估，不涉及音频识别或机器人硬件。仓库内仅有实验代码与复现说明。

## 从零复现

使用 Python 3.12 和 CPU。进入仓库根目录，建议先建虚拟环境。绘图需安装 Noto Sans CJK JP 或微软雅黑。首次运行需联网下载 3.2 MB 的 MIDI 包，之后可离线运行。

Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe reproduce.py --jobs 2
.\.venv\Scripts\python.exe demo.py
```

Linux 或 macOS

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py --jobs 2
python demo.py
```

内存受限时把并行进程数改为 1。脚本会检查原始压缩包、提取两个声部、完成 60 次训练、生成 CSV 和图形并执行验证。重跑会覆盖派生的结果文件。如果网络受限，可从下方原始包链接手动下载，保存为 `data/groove.zip`，无需解压。只有下载失败才需要这一步。

若先检查环境，可运行 `python run.py --quick --jobs 1`。它仅运行第一折的两轮训练，权重存入 smoke，不能代替完整训练。完整运行后，`python verify.py` 可再次检查窗口对齐、分组、权重、阈值与误差分解。

## 复核一个预测

直接运行 `python demo.py` 会取窗口 22992（从 0 计数），使用第 2 折、种子 11 的模型。参考输出为

```text
Median = 546.875 ms | Network = 269.069 ms | Threshold = 80 ms | Final = 269.069 ms
```

实际间隔为 302.084 ms。两种预测的差超过 80 ms，因此改用网络。40 ms 是事后判定预测是否命中的容差。也可按时间先后输入 16 个不小于 40 ms 的间隔。

```sh
python demo.py --fold 2 --seed 11 --gaps 300 150 300 150 300 150 300 150 300 150 300 150 300 150 300 150
```

## 实验设置

- `src/prepare.py` 解析 MIDI 的实际时间，取 4/4 拍的 beat。踩镲音符为 22、26、42、44、46，叮叮镲为 51、53、59。仅保留正力度的起音，距离上次保留的起音不足 40 ms 则合并。每段独立滑窗。踩镲共得到 385 段、114,598 个窗口。
- `src/model.py` 以末 8 项中位数归一化，在对数域计算周期 1 至 8 的平均绝对差及指数加权候选。衰减尺度为 0.15。四种模型 raw、wide、match、full 的输入维数依次为 16、16、24、32，第一层宽度依次为 48、67、48、48，第二层为 24。隐藏层用 ReLU，输出层线性，损失采用平滑绝对误差，平滑系数 0.03。
- `run.py` 按鼓手分为 (8,4)、(1,9)、(5,10)、(7,3)、(2,6)。每折一组测试，下一组循环验证，其余训练。种子为 11、29、47。每轮打乱训练集，批大小 512，Adam 学习率 0.002，训练 24 轮，按验证 MAE 选权重。
- `src/decision.py` 仅在验证集上选择阈值，要求 40 ms 命中率不低于 16 项中位数，再最小化 MAE。只有网络与中位数的绝对差严格超过阈值才采用网络。
- `src/evaluate.py` 合并同一种子的五折测试结果，按窗口计算指标，再对种子求平均。按人等权的配对重采样使用种子 2026，抽样 20,000 次。单独运行评估用 `python -m src.evaluate`。
- `analysis.py` 用 16 项相对离散程度选择预测值作对照，并逐次统计是否进入 40 ms 范围。`robustness.py` 对每次起音施加随机偏移，种子 202612。`transfer.py` 使用冻结的踩镲模型测试叮叮镲。`figures.py` 绘图。

## 结果定位

结果写入 results。参考运行得到中位数 MAE 94.72 ms、H40 69.18%，组合方法 MAE 89.83 ms、H40 69.11%。不同平台的浮点舍入可能改变最优轮次。

| 内容 | 文件 |
| --- | --- |
| 各折样本量与最佳轮次 | folds.csv、epochs.csv |
| 基线、单独网络和组合方法 | metrics.csv、gate_metrics.csv |
| 消融与选择阈值 | gate_controls.csv、gate_selection.csv |
| 按离散程度选择的对照 | control.csv、control_thresholds.csv |
| 命中变化与贡献 | transitions.csv，各组次数跨种子求和，贡献跨种子求均值 |
| 演奏实例 | cases.csv 的第 1 和第 3 条记录 |
| 分人、长停顿与重采样区间 | groups.csv、gate_groups.csv、gate_bootstrap.csv |
| 时间扰动和声部迁移 | jitter.csv、transfer.csv |
| 容差曲线和图形 | tolerance.csv、gate_tolerance.csv、report/figs/ |

metrics.csv 中 switch 为探索性的 8 项窗口规则。报告的组合结果取自 gate_metrics.csv。三次运行重复使用同一批测试窗口，计数不能当作独立样本量。

## 数据来源

[Groove MIDI Dataset v1.0.0](https://magenta.tensorflow.org/datasets/groove)，Magenta，2019。[Gillick 等，ICML 2019](https://proceedings.mlr.press/v97/gillick19a.html)。数据按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 提供。脚本对数据做声部筛选、起音合并、切窗、重新分组与统计。

[原始 MIDI 压缩包](https://storage.googleapis.com/magentadata/datasets/groove/groove-v1.0.0-midionly.zip) 的 SHA-256 为 `651cbc524ffb891be1a3e46d89dc82a1cecb09a57c748c7b45b844c4841dcc1e`。
