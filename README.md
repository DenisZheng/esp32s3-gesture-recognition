# ESP32-S3 Hand Gesture Recognition · ESPDet-Pico

[中文说明](README.zh-CN.md) · [Training guide and results](docs/P2_HAGRID34_TRAINING.md) · [Class IDs](docs/DATA_POLICY.md) · [CoreS3 measurements](firmware/README.md)

**One model detects and classifies all 34 HaGRIDv2 gestures** in a 224×224 frame. It returns a bounding box, a class ID and a confidence score for each detection. Seven two-hand gestures use a single joint box. Class 33 (`no_gesture`) means a visible hand. An empty scene has no class ID.

Use `main` for dataset preparation, training, evaluation and ONNX export. All stages use the [official class order](configs/classes.json). The optional `--num-classes` argument accepts only `34`. Earlier ten-class experiments are archived and their checkpoints are incompatible.

## Research preview

[Download best.pt](https://github.com/DenisZheng/esp32s3-gesture-recognition/releases/download/hagrid34-preview-20261201/best.pt) · [Release notes](https://github.com/DenisZheng/esp32s3-gesture-recognition/releases/tag/hagrid34-preview-20261201)

The RTX 4080 run used 813,198 training images and random initialization. Epoch 200 had the highest validation mAP50–95. The validation row below comes from `results.csv`; the test row is from the separate FP32 evaluation.

| Split | Images | Precision | Recall | mAP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validation, epoch 200 | 99,107 | 96.31% | 92.50% | 97.32% | 78.22% |
| Independent test, FP32 | 165,237 | 96.75% | 94.30% | 98.13% | 79.62% |

The 200-epoch `probe` finished on 2026-12-01. Review of 816 images and research-only acceptance followed on 2026-12-02. The preview weights are from the original run. For a new training run, complete QA **before** using `train`.

`best.pt` is 1,021,006 bytes. SHA256: `4ada1d57b8198b92879bc0709c9c1e9f04420ebf7ac0a047af95f59cd7d5ce2a`. Loading it requires the [pinned ESP-Detection head](docs/ENVIRONMENT.md).

## Reproduce the workflow

Run these commands from the repository root to inspect the configuration offline, without data or a GPU:

```bash
python scripts/check_contract.py
python -m scripts.p1_v2_local plan
python -m scripts.p2_graph_smoke plan
```

1. **Prepare data.** Review the [license](docs/HAGRID_LICENSE_AUDIT.md). The [local builder](docs/P1_DATA_TOOLING.md) expects 34 image directories and 102 annotation files. Use its generated `dataset.yaml` and signed manifest, not the [class reference YAML](configs/hagrid34.yaml).
2. **Train and evaluate.** Follow the [command guide](docs/P2_HAGRID34_TRAINING.md). Select weights and tune thresholds on validation data. Use the independent test split only after freezing the model and settings.
3. **Export and compare.** The self-contained ONNX has [six raw outputs](docs/ARCHITECTURE.md). PyTorch and ONNX Runtime agreed on raw tensors, decoded predictions and class-aware NMS for 81/81 inputs.
4. **Quantize separately.** Use the ONNX and training images only for calibration. On the same 544 previously reviewed validation images, FP32 scored 77.22% mAP50–95 and the optimized W8A8 model scored 73.58%. These figures are separate from the independent test above.

On CoreS3, six fixed inputs produced 234,612 byte-identical INT8 values against the reference. See [device measurements](firmware/README.md) for timing and [acceptance criteria](docs/ACCEPTANCE.md) for live-camera testing.

For noncommercial research only. Keep images, individual annotations, review records, logs and binaries out of Git. See [third-party terms](docs/THIRD_PARTY.md) and [experiment records](experiments/README.md).
