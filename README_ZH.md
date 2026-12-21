# How evaluation window placement affects the ranking of training strategies for P-wave picking

[![Software DOI](https://img.shields.io/badge/Software%20DOI-10.5281%2Fzenodo.25299211-blue.svg)](https://doi.org/10.5281/zenodo.25299211)
[![Data DOI](https://img.shields.io/badge/Data%20DOI-10.5281%2Fzenodo.25502197-green.svg)](https://doi.org/10.5281/zenodo.25502197)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-yellow.svg)](LICENSE)
[![Data License: CC BY 4.0](https://img.shields.io/badge/Data%20License-CC%20BY%204.0-lightgrey.svg)](DATA_LICENSE.md)

[English README](README.md) · [模型与检查点说明](MODELS.md) · [数据来源与验证边界](PROVENANCE.md) · [实验管线](experiments/README.md) · [Online Resources 1–5](Online_Resources/Online_Resources_1_to_5.md)

## 正式发布标识（`v1.0.0`，2026-12-22）

- **GitHub 公开仓库：** [https://github.com/ixijxjgxidj-cmd/p-wave-windowing](https://github.com/ixijxjgxidj-cmd/p-wave-windowing)（Release [`v1.0.0`](https://github.com/ixijxjgxidj-cmd/p-wave-windowing/releases/tag/v1.0.0)）
- **Zenodo 代码 DOI（MIT）：** [`https://doi.org/10.5281/zenodo.25299211`](https://doi.org/10.5281/zenodo.25299211)
- **Zenodo 配套派生数据 DOI（CC BY 4.0）：** [`https://doi.org/10.5281/zenodo.25502197`](https://doi.org/10.5281/zenodo.25502197)

本仓库为《*How evaluation window placement affects the ranking of training strategies for P-wave picking*》（*Earth Science Informatics* 修订版：5 张主表、6 幅主图、Online Resources 1–5 共 22 张编号补表与 4 幅补图）的公开复现包，包含核心分析代码、脱敏后的 E1/E3/E5/E7/E8/E9–E11/TCN40 科学管线、Online Resources 1–5 全精度表格以及 2026-12-21 离线复算套件。全部配对差值采用 **B − A**（展开减去受限）；负值偏向策略 B。

## 快速使用

1. **文件完整性校验（仅依赖 Python 标准库）：**
   ```sh
   python verify.py
   ```
2. **离线复算修订增补项（15 项自动核验，无需下载大文件或 GPU）：**
   ```sh
   python -B -X utf8 Reproduction/replay.py --out replay_results
   ```
3. **基础窗口级复算与图表生成：** 从配套 Zenodo 数据集 DOI（`https://doi.org/10.5281/zenodo.25502197`）下载 `esin-window-data.zip`（以及可选的 `esin-tcn-heads.zip`），保持压缩状态放在仓库目录旁：
   ```sh
   python -m pip install -r requirements.txt
   python reproduce.py --data ../esin-window-data.zip --intervals figures
   ```

## 许可协议

- 作者原创代码：**MIT License**（见 [LICENSE](LICENSE)）
- 作者派生的统计表、整数索引复算数组与读出检查点：**CC BY 4.0**（见 [DATA_LICENSE.md](DATA_LICENSE.md)）
- 原始地震波形、目录与第三方预训练权重（SeisLM-base、SeisBench PhaseNet 等）不在本仓库或 Zenodo 中重新分发，仍适用上游来源许可。
