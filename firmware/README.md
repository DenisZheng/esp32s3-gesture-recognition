# CoreS3 部署记录

本仓库维护 34 类 PT 到 ONNX 的导出与对照。量化实现位于独立工程 `espdl_poc/experiments/espdet_hagrid34_224/`，相机应用位于 `cores3_gesture/`。完整哈希和训练来源见[训练与部署报告](../docs/P2_HAGRID34_TRAINING.md)。

- 2026-12-04：`OPT_EXP3C_RESULT.md` 记录纯 W8A8 `exp3c-distill-gentle-heads`，502,848 字节。5 张验证图和灰图共 234,612 个 INT8 值与参考结果一致。单核纯推理中位数 246.488 ms。
- 2026-12-08：相机工程记录双核实景预览 15.59–15.95 FPS，独立于模型推理频率。记录见部署工作区 `CURRENT_STATUS.md` 和 `cores3_gesture/OFFICIAL_VS_CUSTOM_GESTURE_REPORT.md`。

换模型时先核对哈希、各输出头的量化指数、输入方向和 [34 类编号](../configs/classes.json)。相机前处理、框坐标还原、同帧多目标和真实无手误触发需分别检查。训练脚本不执行刷机。
