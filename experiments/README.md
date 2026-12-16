# 34 类实验记录

每个实验使用独立的 `runs/` 或 `artifacts/` 目录，保留实际运行参数和原始证据。公开说明只引用脱敏后的汇总数据。现有基线见[训练结果与模型哈希](../docs/P2_HAGRID34_TRAINING.md)。

| 需要复核的内容 | 本地证据 |
| --- | --- |
| 数据、用途和签核时间 | 构建时与签核后的 `manifest.aggregate.json` 及各自 SHA256，按阶段分开保存 |
| 训练方式与最优轮次 | `args.yaml`、`p2_evidence.json`、`results.csv` 和权重哈希；区分 `probe` 与 `train` |
| 独立精度 | `p2_eval.json`，标明 `val` 或 `test`、模型哈希和 34 类 AP |
| 导出与数值对照 | `p3_export.json`、`p3_parity.json`，分别记录原始输出、解码与 NMS |
| 量化与部署 | 自包含 ONNX、仅 train 校准的清单哈希、W8A8 产物哈希、固件版本和计时范围 |

使用[实验模板](templates/experiment.json)记录实验编号（如 `YYYYMMDD-p2-hagrid34-s42`）、Git 提交、[上游版本](../upstreams.lock.json)、环境、命令、种子、设备和指标。未实测的字段保留 `null`，状态为 `PENDING`。不同评估集的指标分开记录。

数据、原图、主体标识、私有审核表、模型和固件不进 Git，也不附在 PR 或 CI 日志中。见[发布与授权说明](../docs/THIRD_PARTY.md)。
