# Effects of evaluation-window placement on MAE rankings of training strategies for P-wave picking

[![Software DOI](https://img.shields.io/badge/Software%20DOI-10.5281%2Fzenodo.25541370-blue.svg)](https://doi.org/10.5281/zenodo.25541370)
[![Data DOI](https://img.shields.io/badge/Data%20DOI-10.5281%2Fzenodo.25541372-green.svg)](https://doi.org/10.5281/zenodo.25541372)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-yellow.svg)](LICENSE)
[![Data License: CC BY 4.0](https://img.shields.io/badge/Data%20License-CC%20BY%204.0-lightgrey.svg)](DATA_LICENSE.md)

[English README](README.md) · [模型与检查点说明](MODELS.md) · [数据来源与验证边界](PROVENANCE.md) · [实验管线](experiments/README.md) · [Online Resources 1–5](Online_Resources/Online_Resources_1_to_5.md)

## 正式发布标识（`v1.1.0`，2026-12-23）

- **GitHub 公开仓库：** [https://github.com/ixijxjgxidj-cmd/p-wave-windowing](https://github.com/ixijxjgxidj-cmd/p-wave-windowing)（Release [`v1.1.0`](https://github.com/ixijxjgxidj-cmd/p-wave-windowing/releases/tag/v1.1.0)）
- **Zenodo 代码 DOI（MIT，`v1.1.0`）：** [`https://doi.org/10.5281/zenodo.25541370`](https://doi.org/10.5281/zenodo.25541370)（Concept DOI [`https://doi.org/10.5281/zenodo.25299210`](https://doi.org/10.5281/zenodo.25299210)）
- **Zenodo 配套派生数据 DOI（CC BY 4.0，`v1.1.0`）：** [`https://doi.org/10.5281/zenodo.25541372`](https://doi.org/10.5281/zenodo.25541372)（Concept DOI [`https://doi.org/10.5281/zenodo.25502196`](https://doi.org/10.5281/zenodo.25502196)）

本仓库为《*Effects of evaluation-window placement on MAE rankings of training strategies for P-wave picking*》（*Earth Science Informatics* 终稿：Tables 1–6、Figs. 1–6、Online Resources 1–5 共 22 张编号补表、4 幅补图与 167 张全精度表格）的正式投稿复现包。相比 `v1.0.0`，`v1.1.0` 新增并同步了：

1. **独立官方 CRLBD v1.0.1 测试集评估（Table 3b）：** 使用 30 个冻结主检查点对全部 67,727 条官方测试记录（4,176 次地震、118 个台站，含 32 个训练未见台站）执行一次性评估，代码位于 `experiments/crlbd_official_test/`，汇总与审计文件位于 `source_data/crlbd_official_test/`，完整逐窗 Parquet 预测归档于配套 Zenodo 数据集 `esin-crlbd-official-test-v1.1.0.zip`。
2. **全量统一 10,000 次交叉重采样补充材料（Online Resources 1–5）：** 所有正文及补充材料区间均统一至规范 10,000 次固定基准权重交叉重采样与合并 `w_i/3` 分位数口径（含重绘的 `FigS2.png`）。
3. **v2 终稿出图脚本：** `experiments/revision_20261223/render_figures_v2.py`。

全部配对差值采用 **B − A**（展开减去受限）；计时误差负值偏向策略 B，命中率/检出率/成功率正值偏向策略 B。

## 快速使用

1. **文件完整性校验（仅依赖 Python 标准库）：**
   ```sh
   python verify.py
   ```
2. **离线复算修订增补项（15 项自动核验，无需下载大文件或 GPU）：**
   ```sh
   python -B -X utf8 Reproduction/replay.py --out replay_results
   ```
3. **基础窗口级复算与图表生成：** 从配套 Zenodo 数据集 DOI（`https://doi.org/10.5281/zenodo.25541372`）下载 `esin-window-data.zip`（以及可选的 `esin-tcn-heads.zip`、`esin-crlbd-official-test-v1.1.0.zip`），保持压缩状态放在仓库目录旁：
   ```sh
   python -m pip install -r requirements.txt
   python reproduce.py --data ../esin-window-data.zip --intervals figures
   ```

## 许可协议

- 作者原创代码：**MIT License**（见 [LICENSE](LICENSE)）
- 作者派生的统计表、官方测试集逐窗预测、整数索引复算数组与读出检查点：**CC BY 4.0**（见 [DATA_LICENSE.md](DATA_LICENSE.md)）
- 原始地震波形、目录与第三方预训练权重（SeisLM-base、SeisBench PhaseNet 等）不在本仓库或 Zenodo 中重新分发，仍适用上游来源许可。
