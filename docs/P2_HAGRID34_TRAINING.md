# ESPDet-Pico 34 类训练

`--num-classes 34` 启用 HaGRIDv2 官方 34 类编号。比如 `palm` 为 20、`peace` 为 21、`no_gesture` 为 33。单手标注用 `bboxes` / `labels`，七类双手组合用 `united_bbox` / `united_label`，每组手势对应一个目标框。`no_hand` 继续表示空场景。应用层可把命令手势映射到原来的动作，例如 `peace → two`、`palm → five`，其余类别只显示或忽略。[HaGRIDv2 类别编号](https://github.com/hukenovs/hagrid/blob/cade4dd4ba162832ef2b62b92d89d4d7a2dc2b75/constants.py) · [官方标注格式](https://github.com/hukenovs/hagrid/blob/cade4dd4ba162832ef2b62b92d89d4d7a2dc2b75/README.md)

省略 `--num-classes` 时继续使用现有 10 类模式。为 34 类单独选择数据输出目录、模型 YAML 和 `runs/` 目录。

## 全量训练实测（2026-12-01）

RTX 4080 上的全量 34 类内部 Preview 已从随机权重跑完 **200/200 轮**，于 **2026-12-01 22:11（UTC+8）**结束。训练日志用时 **124.89 小时**，容器退出码为 `0`，`OOMKilled=false`。

- **数据：**训练 / 验证 / 测试分别为 **813,198 / 99,107 / 165,237** 张；使用全部有效样本，不是每类抽 500 张的短跑。图片通过软链接访问，原图未复制。
- **配置：**输入 `224×224`，batch `8`，SGD，FP32，训练 / 验证 workers `4/2`、prefetch `2/1`。复用十类长训的 PyTorch `2.2.0`、CUDA `12.1` 和已打加载补丁的 Ultralytics `8.4.0`。
- **第 200 轮验证集：**Precision `96.31%`、Recall `92.50%`、mAP50 `97.32%`、mAP50–95 `78.22%`。这些不是独立测试集或板卡结果。

**预训练权重：**本次 `best.pt` 已作为预发布上传到 GitHub Release，可直接下载：

```bash
gh release download hagrid34-preview-20261201 \
  --repo DenisZheng/esp32s3-gesture-recognition \
  --pattern best.pt
```

下载地址 `https://github.com/DenisZheng/esp32s3-gesture-recognition/releases/download/hagrid34-preview-20261201/best.pt`，大小 **1,021,006 字节**，SHA256 `4ada1d57b8198b92879bc0709c9c1e9f04420ebf7ac0a047af95f59cd7d5ce2a`。发布后重新下载核对过哈希，公开链接返回 `200`。

权重不进 Git，`last.pt`、模型 YAML、`results.csv`、`args.yaml`、`p2_evidence.json` 和压缩后的完整日志仍只在本地忽略目录 `runs/p2-hagrid34-full-200-local-copy/`。只发布经过哈希核对的这一份 `best.pt`；数据、日志和单体超过 1 MiB 的大文件仍由仓库策略拦截。

该权重仅供内部 Preview 评估：34 类 P3 导出、量化和 CoreS3 验收均未完成，详细边界见 [第三方与授权清单](THIRD_PARTY.md)。

## 准备数据和审核

在训练环境中设置 `HAGRID_IMAGES` 和 `HAGRID_ANNOTATIONS` 为解压后的本地路径。图片需要 34 个类别目录，标注需要 `train`、`val`、`test` 各 34 个 JSON。预检会抽样解码 JPEG，需要 Pillow。10 类训练的图片目录和 30 份标注不足以构建这个版本。

```bash
dataset=data/processed/hagrid34-v2-512
python -m scripts.p1_v2_local build --num-classes 34 --full --link-images \
  --images "$HAGRID_IMAGES" --annotations "$HAGRID_ANNOTATIONS" \
  --output "$dataset" --max-output-gib 160 \
  --license-ack data/reviews/hagrid-license-ack.json
```

构建自带预检。不传 `--full` 才按每类 `500/50/50` 张抽样。全量仍会去重和隔离主体；同一主体跨 split 时按 `train > val > test` 保留，本轮从测试集剔除了 2 个重叠主体的 6 条记录。`--max-output-gib` 也计算被链接的 JPEG 大小，不代表实际磁盘占用。Docker 要能按数据 YAML 的路径访问数据集，也要能读到软链接指向的原图。

正式 `train` 仍需要这份 34 类数据的 QA 和 P1 签核。用以下命令生成抽检包，填写生成的 `review.json`，再验证并应用审核记录。确认研究用途后，填写生成的 `p1-acceptance.json` 并运行 `accept`。

```bash
dataset=data/processed/hagrid34-v2-512
review=data/reviews/hagrid34-qa
python -m scripts.p1_dataset_qa prepare --dataset "$dataset" --output "$review"

# 填写 review.json 后执行
python -m scripts.p1_dataset_qa verify --dataset "$dataset" --workspace "$review" \
  --review "$review/review.json"
python -m scripts.p1_dataset_qa apply --dataset "$dataset" --ack "$review/qa-ack.json"

# 填写 p1-acceptance.json 后执行
python -m scripts.p1_dataset_qa accept --dataset "$dataset" \
  --acceptance "$review/p1-acceptance.json" \
  --license-ack data/reviews/hagrid-license-ack.json
```

## 生成模型配置并训练

在已安装补丁的 P2 环境执行。以下是全量内部 Preview 的参数。`probe` 默认 1 轮，本轮显式指定 200 轮；通过 P1 验收的正式训练使用 `train` 和新的 `--run-dir`。

```bash
python -m scripts.prepare_model_config --num-classes 34 \
  --upstream-yaml external/esp-detection/cfg/models/espdet_pico.yaml

python -m scripts.p2_train probe --num-classes 34 \
  --data data/processed/hagrid34-v2-512/dataset.yaml \
  --model-yaml runs/config/espdet_pico_34.yaml \
  --run-dir runs/p2-hagrid34-full-200 \
  --epochs 200 --batch 8 --imgsz 224 --device 0 --optimizer SGD \
  --workers 4 --val-workers 2 --prefetch-factor 2 --val-prefetch-factor 1

# 独立测试集评估命令，非本轮已执行结果
python -m scripts.p2_train eval --num-classes 34 \
  --data data/processed/hagrid34-v2-512/dataset.yaml \
  --weights runs/p2-hagrid34-full-200/weights/best.pt \
  --run-dir runs/p2-hagrid34-test --split test --workers 4
```

`eval` 会记录整体检测指标及 34 类的 AP50-95。比较误触发率时，两版模型使用同一批留出的手势场景及同一套命令触发规则。此流程覆盖数据准备、PyTorch 训练与 FP32 评估。现有 P3 导出校验、量化和 ESP32-S3 固件仍使用十类约定。
