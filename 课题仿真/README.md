# 畸变拖曳阵时延校正与线谱增强

本工程按新版课程计划书研究何时值得校正，以及何时应保留名义补偿。仿真采用等长阵段切线角模型，先做三阵元解析验算，再运行 E1–E6。

## 运行与检查

在 VS Code 打开 `数值分析课题仿真.code-workspace`。按 **Ctrl+Shift+B** 执行“验证并运行仿真”。F5 对统一入口调试。命令行从仿真工程目录执行：

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -t .
.\.venv\Scripts\python.exe -m towed_array
```

默认配置为 [plan.json](configs/plan.json)，每次运行在 `results` 下生成独立目录。指定新输出目录或重绘已有结果：

```powershell
.\.venv\Scripts\python.exe -m towed_array --output results/my-run
.\.venv\Scripts\python.exe -m towed_array --plot-only results/my-run
```

新运行和 `--plot-only` 都会在运行目录的 `figures` 中生成线列阵几何图和 E2–E6 中文正文图。几何图按该次运行保存的基准配置绘制。图宽为 154 mm，输出矢量 PDF 与 450 dpi PNG。绘图会使用系统可用的中文字体，例如微软雅黑或 Noto Sans CJK SC。

移到其他目录时，复制当前 `towed_array`、`tests`、`configs/plan.json` 和 `requirements.txt`。用 Python 3.10 或以上版本在工程内建立新 `.venv`，然后用该解释器执行 `-m pip install -r requirements.txt`。Windows 使用上面的命令，其他平台的虚拟环境解释器通常为 `.venv/bin/python`。固定依赖版本见 [requirements-locked.txt](requirements-locked.txt)。

## 从哪里读代码

`scene.py` 生成等长阵段和窄带快拍，`observations.py` 构造相邻差分，`solvers.py` 比较四种估计及矩阵分解，`evaluation.py` 在独立快拍上评价。 `calibration.py` 选定并冻结参数，`experiments.py` 组织 E1–E6，`figures.py` 读取保存的数据和统计量。

默认用 100 组独立校准样本和 49 点细网格，以平均相干损失选参。12 个不同带噪条件各运行 500 次。重复出现的基准条件共用同一批试验。每场景的方法共享估计与评价数据。 [输入和产物说明](docs/数据接口.md)

[课程项目报告](../课程项目报告/阅读与查验说明.md)使用上述正式运行的数值及对应中文图。模型公式与文献的位置见[模型依据](docs/模型依据.md)。
