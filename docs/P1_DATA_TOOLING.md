# P1 本地数据工具

训练用已经解压的 HaGRIDv2 512px 数据。正式构建只接受本地目录。运行前阅读[数据规则](DATA_POLICY.md)。

## 许可和目录

从[未签署的模板](templates/p1-license-ack.example.json)另存到 `data/reviews/hagrid-license-ack.json`。审核人核实原始许可后，填写真实审核人、ISO 日期、`permitted_scope=research_only` 和是否接受条款。只接受已确认条款且 PDF 哈希正确的记录。

```text
$HAGRID_IMAGES/<类别>/<标注键>.jpg
$HAGRID_ANNOTATIONS/train/<类别>.json
$HAGRID_ANNOTATIONS/val/<类别>.json
$HAGRID_ANNOTATIONS/test/<类别>.json
```

## 命令分工

| 命令 | 作用 |
| --- | --- |
| `python -m scripts.p1_v2_local plan --num-classes 34` | 离线查看接受的目录布局、类别和分辨率 |
| `python -m scripts.p1_dataset_builder plan --num-classes 34` | 查看抽样配额。默认每类 500/50/50 张，合计 20,400 张 |
| `python -m scripts.p1_v2_local check --num-classes 34 --images "$HAGRID_IMAGES" --annotations "$HAGRID_ANNOTATIONS"` | 检查 34 个来源及 102 份 JSON，抽查训练集键名、JPEG 解码和尺寸 |
| `python -m scripts.p1_v2_local build` | 在新目录构建。全量需 `--full`；使用 `--link-images` 时原图路径必须长期有效 |
| `python -m scripts.p1_dataset_builder verify --output "$dataset"` | 核对构建产物和清单，读取当前 QA 状态，不代替签核 |
| `python -m scripts.p1_dataset_qa status --dataset "$dataset"` | 查看人工 QA、研究用途和 `P1_pass` |

完整命令按[训练手册](P2_HAGRID34_TRAINING.md)执行。抽检包生成后可用 `python -m scripts.p1_qa_server --workspace "$review"` 在本机回环地址查看和保存逐图审核，勿公开端口。抽检包绑定具体数据集和清单哈希。

## 独立检查工具

`scripts.hagrid_p1` 支持审计已授权本地标注和小样本转换，沿用官方类别编号。小样本审计遇到跨划分主体会直接报错；全量构建器按[主体优先级](DATA_POLICY.md)处理并记录剔除数。小样本输出不能用于正式训练。

`scripts.hagrid_zip_range` 和 `scripts.hagrid_image_zip64` 可检查已固定索引的部分压缩包。详见 [ZIP64 说明](P1_IMAGE_ZIP64.md)。它们不能替代本地全量数据。
