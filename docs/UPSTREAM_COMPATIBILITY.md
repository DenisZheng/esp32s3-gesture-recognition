# Upstream compatibility audit — pinned code, 2026-10-20

| Source | Pinned revision | Relevant code / observation | Conclusion |
|---|---|---|---|
| ESP-Detection | `28de5902a357d99dd9a5db0f52905255641c5a78` | [`cfg/models/espdet_pico.yaml`](https://github.com/espressif/esp-detection/blob/28de5902a357d99dd9a5db0f52905255641c5a78/cfg/models/espdet_pico.yaml) `nc: 1`; [`nn/modules/esp_head.py`](https://github.com/espressif/esp-detection/blob/28de5902a357d99dd9a5db0f52905255641c5a78/nn/modules/esp_head.py) `ESPDetect(nc)` `cv3` | 自定义检测头已用于 34 类训练 |
| ESP-Detection | same | [`deploy/export.py`](https://github.com/espressif/esp-detection/blob/28de5902a357d99dd9a5db0f52905255641c5a78/deploy/export.py) exports box0 score0 box1 score1 box2 score2, ONNX opset 13 | 34 类六输出与固定形状已核对 |
| ESP-Detection | same | [`train.py`](https://github.com/espressif/esp-detection/blob/28de5902a357d99dd9a5db0f52905255641c5a78/train.py) `YOLO('cfg/models/espdet_pico.yaml')` if `pretrained_path` absent, but defaults include CPU, 1200 epochs, batch=128 | Scratch path exists; override resource settings; test exact Ultralytics version |
| ESP-Detection | same | [`deploy/eval_quantized_model.py`](https://github.com/espressif/esp-detection/blob/28de5902a357d99dd9a5db0f52905255641c5a78/deploy/eval_quantized_model.py) `NC=1` in PPQ inference, fixed-size reshape and simulated `Detect(nc=NC)` | 单类假设不适用于 34 类评估 |
| ESP-Detection | same | [`deploy/quantize.py`](https://github.com/espressif/esp-detection/blob/28de5902a357d99dd9a5db0f52905255641c5a78/deploy/quantize.py) `target`, 8-bit; calibration ToTensor then Resize (no letterbox) | Quantization export API present; input preprocessing parity open |
| ESP-Detection | same | [`deploy/espdet_model_template/espdet_detect.cpp`](https://github.com/espressif/esp-detection/blob/28de5902a357d99dd9a5db0f52905255641c5a78/deploy/espdet_model_template/espdet_detect.cpp) pads letterbox=114, RGB565 on S3; `top_k=10` | top_k 限制检测数量，与 34 类通道数无关 |
| ESP-DL | `v3.3.14` => `5acd1c9992af4afb0fa80c221a676982b11381b8` | [`dl_detect_espdet_postprocessor.cpp`](https://github.com/espressif/esp-dl/blob/v3.3.14/esp-dl/vision/detect/dl_detect_espdet_postprocessor.cpp) loops `c < score->shape[3]` and writes `category=c` | Multiclass score candidates parsed |
| ESP-DL | same | [`dl_detect_postprocessor.cpp`](https://github.com/espressif/esp-dl/blob/v3.3.14/esp-dl/vision/detect/dl_detect_postprocessor.cpp) IoU suppression has **no `category` equality guard** | NMS class-agnostic; overlapping different-gesture hands risk suppression; adapt/test |
| ESP-DL | same | [`esp-dl/idf_component.yml`](https://github.com/espressif/esp-dl/blob/v3.3.14/esp-dl/idf_component.yml) includes ESP32-S3 and IDF >= 5.3 | IDF 5.4.4 符合声明范围，实测见独立板端记录 |
| ESP-PPQ | `e8881cb9ea5ba18d314fe84c9ca2ab23a27da6dd` | [`esp-ppq`](https://github.com/espressif/esp-ppq) and ESP-DL quantization tutorial | 34 类 W8A8 产物以独立量化工程的模型哈希为准 |
| HaGRID | code `Hagrid_v2-1M` => `cade4dd4ba162832ef2b62b92d89d4d7a2dc2b75` | [`converters/hagrid_to_yolo.py`](https://github.com/hukenovs/hagrid/blob/Hagrid_v2-1M/converters/hagrid_to_yolo.py) can use `united_bbox` for joint gestures; `labels` and `user_id` in annotations | **Cannot trust converter blindly** for independent-hand classes/splits |
| Official gesture example | ESP-DL tag v3.3.14 | [`hand_gesture_recognition/README.md`](https://github.com/espressif/esp-dl/blob/v3.3.14/examples/hand_gesture_recognition/README.md) | 官方两阶段示例的类别表不作为本项目训练标签 |

## Current ESP-DL version and one-model image size (source-verified)

- The latest *published non-prerelease GitHub Release* checked on **2026-10-20** is **[v3.3.14](https://github.com/espressif/esp-dl/releases/tag/v3.3.14)**, published 2026-10-19. Its annotated tag dereferences to `5acd1c9992af4afb0fa80c221a676982b11381b8` (not its annotation object's SHA). We use this fixed version for reproducible P0/P1 work rather than tracking moving `master`. New releases require a reviewed lock update + regression tests, not a silent change.
- Official full-scene **hand detection** uses [ESPDet-Pico 224x224](https://github.com/espressif/esp-dl/blob/v3.3.14/models/hand_detect/README.md). Official [MobileNetV2 hand classification](https://github.com/espressif/esp-dl/blob/v3.3.14/models/hand_gesture_recognition/README.md) uses **128x128** *after detection crops the hand*. The official recognition pipeline uses **two models**, while our gesture-recognition PoC uses one **224x224 ESPDet-Pico nc=34** model that emits individual or joint gesture boxes and class scores. See [INPUT_RESOLUTION.md](INPUT_RESOLUTION.md).
- **NMS did not get fixed for our use case by v3.3.14**: its pinned `dl_detect_espdet_postprocessor.cpp` and `dl_detect_postprocessor.cpp` have the same source blob SHAs as v3.3.13 (`96c702e21eef62ddb8db8717ad76aba733967cb2` and `a1a68471593fe6f6c01ecdb41f559e593d962e0d`). Class-agnostic suppression is still an open integration test and design risk; do not mark it PASS.

## Reproducible source pins

Use `upstreams.lock.json` as the exact source list. The Git commit of an upstream code repository does **not** pin downloaded HaGRID image/annotation archives; the selected dataset version, URL, license and SHA256 must be independently recorded in each local manifest. ESP-IDF v5.4.4 annotated tag dereferences to commit `296b6eab9445fd720e71aecab961e2d3fbca9944`.

## 实测与待核对项

- 固定 ESP-Detection 提交和 Ultralytics 8.4.0 完成了 34 类训练、导出和主机端对照。查看[训练手册](P2_HAGRID34_TRAINING.md)和[独立板端记录](../firmware/README.md)。
- 核对新固件时需特别检查 RGB565、缩放补边和交叠手势的 NMS 行为。主机端与板端的 NMS 不能直接视为等价。
- HaGRID 自定义 PDF 的审计结果和研究范围见[许可记录](HAGRID_LICENSE_AUDIT.md)。
