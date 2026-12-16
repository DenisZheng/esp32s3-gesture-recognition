# ESPDet-Pico 34 类训练

本仓库只训练、评估和导出 **HaGRIDv2 官方 34 类**。省略类别参数时使用 34；下文显式写 `--num-classes 34`，便于核对日志。数据清单、YAML 和权重都必须采用[同一套编号](../configs/classes.json)，例如 `palm=20`、`peace=21`、`two_up=28`、`no_gesture=33`。空场景 `no_hand` 没有类别编号。

普通手框用 `bboxes` / `labels`，七类双手组合用 `united_bbox` / `united_label`，每组一个框。见[数据规则](DATA_POLICY.md)、[上游类别表](https://github.com/hukenovs/hagrid/blob/cade4dd4ba162832ef2b62b92d89d4d7a2dc2b75/constants.py)和[标注格式](https://github.com/hukenovs/hagrid/blob/cade4dd4ba162832ef2b62b92d89d4d7a2dc2b75/README.md)。

## 全量训练实测（2026-12-01）

**建议沿用第 200 轮的 `best.pt` 作为 FP32 基线。** RTX 4080 从头训练 200/200 轮，最高验证集 mAP50–95 出现在最后一轮。2026-12-01 22:11（UTC+8）结束，日志为 `200 epochs completed in 124.890 hours.`，含最后复评的入口耗时 449,860.68 秒。运行记录为退出码 0、`OOMKilled=false`。

- **数据：**train / val / test 分别为 813,198 / 99,107 / 165,237 张，共 1,077,542 张。用 train 更新权重，每轮在 val 上评估并选模。原图通过软链接读取。
- **实参：**224×224，batch 8，SGD，FP32，workers 4/2，预取 2/1（训练/验证），seed 20261022。Python 3.10.13、PyTorch 2.2.0、CUDA 12.1、Ultralytics 8.4.0 加[加载补丁](P2_ULTRALYTICS_PATCH.md)。日志中的 `ESPDetect` 为 34 类，训练网络有 365,700 个参数。
- **初始化：**本轮是 `probe --epochs 200`，传入 `espdet_pico_34.yaml`，没有传入 PT，`resume=False`。虽然 `args.yaml` 保留 `pretrained: true`，入口记录为 `pretrained_weights_loaded=false`，完整日志没有预训练权重迁移记录。
- **审核时间：**2026-11-26 启动时，`p2_evidence.json` 记录 `dataset_human_qa_status=PENDING`、`dataset_p1_pass=false`。2026-12-02 的后续签核记录为 34×24 张，816/816 通过，`P1_pass=true`，`research_only_training`，`commercial_use=false`。这次签核没有重跑训练，之前的权重仍标为 Preview。新训练先签核再用 `train`。

### 训练曲线和独立测试

| 来源 | Precision | Recall | mAP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: |
| val 第 1 轮 | 11.98% | 71.19% | 37.64% | 23.13% |
| val 第 50 轮 | 95.33% | 90.14% | 96.06% | 74.77% |
| val 第 100 轮 | 95.61% | 91.05% | 96.54% | 75.91% |
| val 第 150 轮 | 95.93% | 91.77% | 96.90% | 76.95% |
| val 第 200 轮 | 96.31% | 92.50% | 97.32% | **78.22%** |
| val 训练结束后复评 `best.pt` | 96.28% | 92.52% | 97.32% | **78.22%** |
| test 独立 FP32 评估（2026-12-02 记录） | 96.75% | 94.30% | 98.13% | **79.62%** |

逐轮值来自 `results.csv`。第 150 至 200 轮，验证集框损失从 0.81763 降至 0.79326，分类损失从 0.50033 降至 0.47245，mAP50–95 提高 1.267 个百分点，其中最后 10 轮提高 0.322 个百分点。验证指标在末段仍有改善，没有依据把更早的轮次换成基线。训练结束后单独验证了 `best.pt`，该行取自 `p2_evidence.json` 的 `validation_metrics`。

独立 test 的逐类 AP50–95 最低三项是 `no_gesture` 59.92%、`mute` 67.34%、`dislike` 70.93%。`no_gesture` 指可见的手，不能用它推断空画面误检率。后续错例分析和阈值选择用 val，模型固定后才做独立测试。test 行及逐类值引自当时的评估记录，本地副本没有原始报告。逐类复核需要训练工作区的 `runs/p2-hagrid34-test-20261202-r3/p2_eval.json`。

### 获取和核对权重

本次仅将 `best.pt` 作为 [GitHub 预发布附件](https://github.com/DenisZheng/esp32s3-gesture-recognition/releases/tag/hagrid34-preview-20261201)公开。在空目录中下载：

```bash
gh release download hagrid34-preview-20261201 \
  --repo DenisZheng/esp32s3-gesture-recognition \
  --pattern best.pt
```

下载地址 `https://github.com/DenisZheng/esp32s3-gesture-recognition/releases/download/hagrid34-preview-20261201/best.pt`，大小 **1,021,006 字节**，SHA256 `4ada1d57b8198b92879bc0709c9c1e9f04420ebf7ac0a047af95f59cd7d5ce2a`。发布后重新下载核对过哈希，公开链接返回 `200`。

本地忽略目录 `runs/p2-hagrid34-full-200-local-copy/` 保存 `weights/{best,last}.pt`、`espdet_pico_34.yaml`、`results.csv`、`args.yaml`、`p2_evidence.json`、压缩日志和构建时的 `dataset/manifest.aggregate.json`。训练快照清单的 SHA256 为 `d017a5f83a9d455fc05a613117d9b152c1d9f2a6f18d3732d43dd8574686ca7d`，与训练证据一致。它不能代替后续签核的清单。训练结果分析和主机端 ONNX 推理均可离线完成。

数据与模型只用于非商业研究训练和评估。私有图片、审核表、训练日志和模型不进 Git；此预发布不授权上传其他产物。见[第三方与授权清单](THIRD_PARTY.md)。

## 准备数据和审核

以下是新实验的复现步骤。先按[环境说明](ENVIRONMENT.md)准备固定版本的 P2 环境，核对[许可原文和 SHA256](HAGRID_LICENSE_AUDIT.md)，在私有目录填写 [许可表模板](templates/p1-license-ack.example.json)。`HAGRID_IMAGES` 指向解压后的 34 个类别目录，`HAGRID_ANNOTATIONS` 指向含 `train`、`val`、`test` 的目录，每个划分 34 份 JSON。JPEG 解码需 Pillow。

```bash
dataset=data/processed/hagrid34-v2-512
python -m scripts.p1_v2_local check --num-classes 34 \
  --images "$HAGRID_IMAGES" --annotations "$HAGRID_ANNOTATIONS"
python -m scripts.p1_v2_local build --num-classes 34 --full --link-images \
  --images "$HAGRID_IMAGES" --annotations "$HAGRID_ANNOTATIONS" \
  --output "$dataset" --max-output-gib 160 \
  --license-ack data/reviews/hagrid-license-ack.json
python -m scripts.p1_dataset_builder verify --output "$dataset"
```

构建会再次预检。不传 `--full` 时每类抽样 500/50/50 张。全量构建按 `train > val > test` 隔离主体，本轮从 test 剔除了 2 个重叠主体的 6 条记录，另丢弃 67 条跨划分同内容记录。`--max-output-gib` 也计算被链接的 JPEG 大小。Docker 必须能按数据 YAML 内的路径访问数据集和软链接目标，校验文件哈希不能替代人工检查。

正式 `train` 仍需要这份 34 类数据的 QA 和 P1 签核。用以下命令生成抽检包，填写生成的 `review.json`，再验证并应用审核记录。确认研究用途后，填写生成的 `p1-acceptance.json` 并运行 `accept`。

```bash
dataset=data/processed/hagrid34-v2-512
review=data/reviews/hagrid34-qa
python -m scripts.p1_dataset_qa prepare --dataset "$dataset" --output "$review" --per-class 24

# 填写 review.json 后执行
python -m scripts.p1_dataset_qa verify --dataset "$dataset" --workspace "$review" \
  --review "$review/review.json"
python -m scripts.p1_dataset_qa apply --dataset "$dataset" --ack "$review/qa-ack.json"

# 填写 p1-acceptance.json 后执行
python -m scripts.p1_dataset_qa accept --dataset "$dataset" \
  --acceptance "$review/p1-acceptance.json" \
  --license-ack data/reviews/hagrid-license-ack.json
python -m scripts.p1_dataset_qa status --dataset "$dataset"
```

## 生成模型配置并训练

确认 `human_visual_decode_and_legal_qa_status=PASS`、`P1_pass=true` 和 `legal_clearance_status=RESEARCH_ONLY_TRAINING_ONLY` 后执行。每次用新的输出目录。以下参数与 Preview 一致，入口改用正式的 `train`。`probe` 默认 1 轮，只用于确有授权的流程检查。

```bash
python -m scripts.prepare_model_config --num-classes 34 \
  --upstream-yaml external/esp-detection/cfg/models/espdet_pico.yaml

run="$PWD/runs/p2-hagrid34-scratch-01"
python -m scripts.p2_train train --num-classes 34 \
  --data "$dataset/dataset.yaml" --model-yaml runs/config/espdet_pico_34.yaml \
  --run-dir "$run" --epochs 200 --batch 8 --imgsz 224 --device 0 \
  --optimizer SGD --lr0 0.01 --lrf 0.01 --seed 20261022 \
  --mosaic 1.0 --close-mosaic 0 \
  --workers 4 --val-workers 2 --prefetch-factor 2 --val-prefetch-factor 1

# 只在模型冻结后做独立测试；日常比较改用 --split val 和单独的结果目录。
python -m scripts.p2_train eval --num-classes 34 \
  --data "$dataset/dataset.yaml" --weights "$run/weights/best.pt" \
  --run-dir "${run}-test" --split test --workers 4
```

`eval` 在 `p2_eval.json` 中记录模型哈希、划分、整体指标及按官方编号排列的 34 类 AP50–95。训练、评估和导出都需要固定版 ESP-Detection 自定义检测头。

## ONNX 导出与真实图像数值对照（2026-12-02）

用固定 P3 镜像和 ESP-Detection commit `28de5902a357d99dd9a5db0f52905255641c5a78`，从同一 `best.pt` 导出 224×224、batch 1、opset 13 的 ONNX。`onnx.checker` 通过；单输入为 `[1,3,224,224]`，6 个输出名称为 `box0/score0`、`box1/score1`、`box2/score2`，三个分类输出通道均为 34。ONNX 为 1,491,490 字节，SHA256：`d58328f4b1ce70b0e0ffdd006120a6b4a7e3162ea340e5e87368af5c81991d02`。

使用一张全量验证集真实图像，按固定 224 letterbox、BGR→RGB、CHW、`float32 / 255` 预处理，对比 PyTorch 和 ONNX Runtime 的 6 个原始输出张量。容差 `atol=1e-4, rtol=1e-3` 下全部 `allclose=true`，最大绝对误差 `9.3461e-5`。权重 SHA256 仍为 `4ada1d57b8198b92879bc0709c9c1e9f04420ebf7ac0a047af95f59cd7d5ce2a`。

在能读取权重和验证图的 P3 环境中，设置 `WEIGHTS` 为本轮 `best.pt` 路径、`VAL_IMAGE` 为一张验证图。示例是单图检查，追加多个 `--image` 才会逐图对照：

```bash
python -m scripts.p3_eval export --num-classes 34 \
  --weights "$WEIGHTS" --run-dir runs/p3-hagrid34-export-01
python -m scripts.p3_eval parity --num-classes 34 \
  --weights "$WEIGHTS" --onnx runs/p3-hagrid34-export-01/best.onnx \
  --image "$VAL_IMAGE" --conf 0.25 --iou 0.7 --max-det 300 \
  --run-dir runs/p3-hagrid34-parity-01
```

本地副本 `runs/p3-hagrid34-export-20261202-local-copy/best.onnx` 自带权重，做 ONNX 推理或校准无需 PT。原始报告相对 P3 工作区为 `runs/p3-hagrid34-export-20261202/p3_export.json` 和 `runs/p3-hagrid34-parity-20261202/p3_parity.json`。

### 多图解码与 NMS 对照

在训练服务器的 P3 容器内用 CPU 运行 `python -B -m scripts.p3_eval parity --num-classes 34`，沿用上面的权重和 ONNX；用 `--image` 逐个传入固定样本。固定种子 `20261202` 在验证集每类取 2 张，额外取 12 张具有不同类别标注的多框图，共 80 张，覆盖 34 类和全部 7 类双手组合，其中 26 张带多个标注框。验证集中没有空标签图，另加 1 张合成灰图试空输入；未使用测试集。

| 检查 | 实测结果 |
| --- | --- |
| 六个原始输出，`atol=1e-4, rtol=1e-3` | 81/81 通过 |
| 解码，框绝对误差 ≤ 0.01 输入像素，概率绝对误差 ≤ `5e-5` | 81/81 通过；实际最大误差分别为 `0.00220` 像素和 `7.54e-6` |
| 按类别 NMS，置信度阈值 `0.25`、IoU 阈值 `0.7` | 81/81 通过；108 个框逐一同类匹配，最小 IoU `0.999992`，坐标和分数的最大误差分别为 `0.000244` 像素和 `4.23e-6` |

首次将原始张量的相对容差用于解码坐标时，2 张图各有一个接近 0 的坐标分量超差；NMS 结果不受影响。按像素和概率分开验收后，用同一批图复测，容器退出码为 `0`。合成灰图在两端均无检测，这不代表真实无手场景的误检率。

多图报告：P3 工作区的 `runs/p3-hagrid34-decode-nms.dMgaCZ19/pixel-score-recheck/comparison/p3_parity.json`。这里对照的是主机端解码与 Ultralytics NMS。板端证据单列如下。

## 量化与 CoreS3 实测记录

独立部署工程 `espdl_poc/experiments/espdet_hagrid34_224/` 的 `OPT_EXP3C_RESULT.md` 记录了 2026-12-04 的优化和板测。校准只使用 train 的 272 张图（每类 8 张，种子 20261202）。`.calibration-train/calibration_manifest.json` 的 SHA256 为 `51e328362e7f6228c0a2f5a3c56cba38a28f962a20c92f46c0691caadf7580fc`，引用同一 ONNX 和后续数据清单 `b590f93a052f6da941d34ffd2aac4a0fb56b1551738a7d844886914a1a717d7a`。这与训练启动时的清单哈希不同。

复现时按独立工程的 `REPRODUCE.md` 核对 272 张训练图的大小和哈希，使用自包含的 `best.onnx`，不用 PT。新实验单独建目录，不覆盖已冻结的模型、校准材料和验证报告。

- **从 val 划出的同一批 544 张历史留出图：**FP32、原 W8A8 和优化版 `exp3c-distill-gentle-heads` 的 mAP50–95 分别为 77.22%、63.11%、73.58%。优化版比原版提高 10.47 个百分点，距同批 FP32 还有 3.64 个百分点。这批图已用于比较，不能当作独立 test。
- **冻结产物：**纯 W8A8 `model.espdl`，502,848 字节，SHA256 `389e8418d4ca3af5381977c821df9dacc1f6c76aff68224cd51d90ac2552d21e`。6 组固定输入的 234,612 个 INT8 输出逐字节一致。单核纯推理中位数 246.488 ms，不含预处理、解码、NMS 和显示。
- **相机：**独立 `cores3_gesture` 工程 2026-12-08 记录了双核实景预览 15.59–15.95 FPS。预览刷新率不是模型推理帧率。新场景的误触发率和完整量化 test 指标仍需单独测量。
