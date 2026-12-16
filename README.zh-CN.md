# ESP32-S3 手势识别与定位：ESPDet-Pico 34 类

[English](README.md) · [训练手册与完整结果](docs/P2_HAGRID34_TRAINING.md) · [类别编号](docs/DATA_POLICY.md) · [部署记录](firmware/README.md)

`main` 是当前入口。单个模型读取 224×224 整帧，输出位置、手势和置信度。七类双手组合各用一个联合框。`no_gesture=33` 表示画面中有手，空场景没有类别编号。

数据、训练、评估和导出统一使用 HaGRIDv2 官方编号 0–33。省略类别参数时默认 34，显式指定时只接受 `--num-classes 34`。旧十类实验只保留历史记录，不能复用其数据配置、签核包或权重。

## 研究预发布

[下载 best.pt](https://github.com/DenisZheng/esp32s3-gesture-recognition/releases/download/hagrid34-preview-20261201/best.pt) · [发布说明](https://github.com/DenisZheng/esp32s3-gesture-recognition/releases/tag/hagrid34-preview-20261201) · [文件哈希与训练曲线](docs/P2_HAGRID34_TRAINING.md)

RTX 4080 使用 813,198 张训练图从头训练。2026-12-01 完成 200 轮 `probe`，第 200 轮验证集 mAP50–95 最高。12 月 2 日完成 816 张抽检和研究用途签核，预发布权重仍是签核前的这一次训练结果。

| 划分 | 图片数 | 精确率 | 召回率 | mAP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 验证集，第 200 轮 | 99,107 | 96.31% | 92.50% | 97.32% | 78.22% |
| 独立测试集，FP32 | 165,237 | 96.75% | 94.30% | 98.13% | 79.62% |

## 操作速查

新实验先准备[固定环境](docs/ENVIRONMENT.md)，完成[许可确认](docs/HAGRID_LICENSE_AUDIT.md)和[数据审核](docs/P1_DATA_TOOLING.md)后再正式训练。

| 目的 | 入口 | 先核对什么 |
| --- | --- | --- |
| 离线查看类别与数据要求 | `python -m scripts.p1_v2_local plan --num-classes 34` | [官方编号和组合框](docs/DATA_POLICY.md) |
| 构建全量数据 | `scripts.p1_v2_local build` | 本地许可表、34 个图片目录、三个划分的标注；使用 `--full` |
| 签核 | `scripts.p1_dataset_qa` | 依次执行 `prepare → verify → apply → accept → status`，人工逐图核查 |
| 训练 | `scripts.prepare_model_config`、`scripts.p2_train train` | 新路径、模型 YAML、已签核的数据集、[加载补丁](docs/P2_ULTRALYTICS_PATCH.md) |
| 评估 | `scripts.p2_train eval` | 明确选 `--split val` 或 `--split test`，保存 `p2_eval.json` |
| 导出与对照 | `scripts.p3_eval export`、`scripts.p3_eval parity` | PT 与 ONNX 来自同一次训练；对照用验证图 |
| 量化、上板 | [独立部署工程记录](firmware/README.md) | 自包含 ONNX、仅 train 校准、W8A8 产物哈希 |

各模块用 `python -m` 调用。加载预发布 PT 需要固定版 ESP-Detection 自定义检测头。自包含 ONNX 可单独推理，三个尺度的分数输出各有 34 个通道。详见[输入输出约定](docs/ARCHITECTURE.md)。

## 导出和板测结果

- PyTorch 与 ONNX Runtime 的原始张量、解码、按类别 NMS 对照均为 81/81 通过。
- 在同一批从验证集划出的 544 张历史留出图上，FP32 与优化版 W8A8 的 mAP50–95 分别为 77.22% 和 73.58%。独立 test 不参与校准、方案选择或调参。
- CoreS3 的 6 组固定输入共 234,612 个 INT8 值与参考输出逐字节一致。实景预览刷新率和模型推理速度分开记录，见[板端报告](firmware/README.md)。

本项目仅限非商业研究。图片、逐人标注、签核表、日志和二进制产物留在 Git 之外。见[实验记录](experiments/README.md)与[第三方许可](docs/THIRD_PARTY.md)。
