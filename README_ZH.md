# 评估窗位置如何影响 P 波拾取训练策略的排名

**合并版图件。** 请用本目录的代码重绘定稿图 3–5。完整复算时，从 `p-wave-windowing-reproduction.zip` 取出 `esin-window-data.zip` 和 `esin-tcn-heads.zip`，放在本目录的同级。数据、模型参数和统计方法均未变化。

本仓库对应 2026 年 12 月 16 日合稿的 ESIN v4 论文 *How evaluation window placement affects the ranking of training strategies for P-wave picking*。正文表 1–3、图 1–5 和四份在线补充材料均按这版整理。

## 第一次运行

解压总包后，进入 `p-wave-windowing` 目录。在 Python 3.13 环境运行以下命令。`verify.py` 只依赖标准库。安装依赖后可离线复现图表。

```sh
python verify.py
python -m pip install -r requirements.txt
python reproduce.py
```

打开 `results/Tables.md` 查看三张正文表。五张图输出到 `results/figures/`，默认提供 PDF 和 PNG。`results/verification.json` 记录本次实际执行了哪些检查。`--formats pdf png svg eps tiff` 可输出全部五种格式。版面优先使用 Arial，缺少该字体时会使用替代字体。

## 从逐窗预测复算

把 `esin-window-data.zip` 放在 `p-wave-windowing` 的同级目录。总包已按这个结构放好。保留 ZIP 即可，程序也支持传入解压后的数据目录。

```sh
python reproduce.py --data ../esin-window-data.zip --intervals figures
```

程序核对 13 张 Parquet 表的 SHA-256，重建希腊训练、选模和留出分组、两套截窗及巴西密集移窗抽样，复算 278,663 个评估窗、76,354 个完整窗对上的 168 组比较和 504 组分种子结果。`--intervals figures` 复算 94 个配对区间和 120 个单模型区间。若只需要点估计，可省略 `--intervals figures`。复算明细为 `results/recomputed_*.csv`。

训练 A 将参考到时限制在窗口中间 24 秒，训练 B 扩展到靠近窗边的位置。差值始终是 B 减 A，负值表示 B 的误差更小。固定网格按事件、记录、窗口逐层等权。分组条件误差在组内重新计算权重，各组对总体的贡献保留原始全样本权重。加州和巴西的完整窗对使用不同权重，代码与补充材料分别保留了这两种定义。

## 使用模型

`esin-tcn-heads.zip` 单独保存 36 个自训 TCN 读出头及共享标准化参数。参数为不含 pickle 的 NPZ。以下自检会用合成数据检查 HDF5 读取、六种原生采样率、常规特征、训练及选模，并读取全部参数。

```sh
python -m pip install -r requirements-models.txt
python check_models.py --heads ../esin-tcn-heads.zip
```

用 `predict.py` 预测自己的三分量波形。输入为 100 Hz、按 ZNE 排列、每窗 3,001 点的 NumPy 数组。常规输入 C 可直接运行。Z 和 CZ 另需上游 SeisLM-base，PhaseNet 另需两套上游模型。完整命令、版本和训练内存说明见 [MODELS.md](MODELS.md)。

## 复现边界

- 加州 PhaseNet 仅有已核验的汇总值及配对明细。逐窗重算覆盖太平洋西北和巴西的 12 项 PhaseNet 点估计。PhaseNet 配对区间及部分补充分析沿用归档结果。
- 加州仅 Z 输入、20 轮、窗尾组的区间下限未通过历史独立复核，仍留空并标记 `lower_unverified`。该项不进入正文 40 轮的 C 和 CZ 主结果。
- 本地验收覆盖逐窗结果复算、区间重放、真实巴西波形抽查和合成数据训练自检。完整 CRLBD 训练没有重跑。图 2 附带一段经过去均值处理的公开台网波形。完整波形集、第三方预训练权重和历史训练环境由各自的来源提供。
- [来源与使用边界](PROVENANCE.md)列有原始数据入口、模型版本和已知限制。本副本用于匿名审阅。
