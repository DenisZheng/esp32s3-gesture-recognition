# 单模型 34 类手势识别的整帧输入

沿用 2026-10-20 的分辨率决策 `P0-IMG-001`，基线为 224×224×3。

## Goal first: gesture recognition, not merely hand detection

ESPDet-Pico 在一张整帧图像上同时输出位置、手势和置信度。普通手势按手标框，七类双手组合用一个联合框。没有额外的手部裁剪分类阶段。

## Why official models have two image sizes

| Official ESP-DL v3.3.14 component | Model | Input | Data seen by model | Role |
|---|---|---|---|---|
| [hand_detect/README.md](https://github.com/espressif/esp-dl/blob/v3.3.14/models/hand_detect/README.md) | ESPDet-Pico | **224 x 224 x 3** | Whole camera scene, letterboxed | Find hand bounding boxes |
| [hand_gesture_recognition/README.md](https://github.com/espressif/esp-dl/blob/v3.3.14/models/hand_gesture_recognition/README.md) | MobileNetV2-0.5 | **128 x 128 x 3** | **Already cropped** hand ROI | Classify a hand |
| **本项目** | ESPDet-Pico，`nc=34` | **224 × 224 × 3** | 整帧等比缩放并补边 | 同时识别和定位手势 |

The official [hand gesture recognition example](https://github.com/espressif/esp-dl/blob/v3.3.14/examples/hand_gesture_recognition/README.md) uses both models. Source [hand_gesture_recognition.cpp](https://github.com/espressif/esp-dl/blob/v3.3.14/models/hand_gesture_recognition/hand_gesture_recognition.cpp) calls classification on *each detection crop* (`run_crop`); `128` is **not** a demonstrated resolution for full-scene detection with the ESPDet-Pico 34-class head.

## Selection and measurable hypotheses

- **P2/P3/P4 default**: one 224x224 input, original RGB frame via deterministic letterbox with pad 114; class count 34. Train/validation/calibration/firmware agree on crop, color, padding, normalization and bbox inversion. Always record exact preprocessed tensor shape and hash.
- **Why 224**: preserves more hand/finger detail when multiple hands appear, small/distant fingers exist, or hand occupies only part of frame. It follows the reference detector input for the full scene while retaining shared features for detection and classification. This is an *engineering hypothesis*, not verified superiority for our dataset or device.
- **128 risk**: reducing whole-frame 224 to 128 gives only `128^2/224^2 = 0.3265` as many pixels; fingers shrink, anchor grids become coarser, and multi-hand/overlap recall may degrade. The smaller total pixel count is not a proven linear model speed improvement. The official 128 classifier avoids this issue by first cropping the hand using a separate detector, which our project explicitly forbids.
- **Optional P5 studies**: 160x160, 192x192, 224x224 (and 128x128 only as a *separately trained detector ablation* if warranted). All must keep `nc=34`, one model, official individual and joint gesture boxes and equal evaluation data. Measure per-class mAP/recall, no-hand false positives, small-hand recall, dual-hand correctness, p50/p95 inference/end-to-end latency, heap+PSRAM and wall power if available. Never replace the P2 baseline silently.
- **No unsupported throughput claim**: official v3.3.14 model documentation reports S3 hand detection model time **123.6ms** at 224 and MobileNetV2 classification model time **115.4ms** at 128 on *different model tasks*. These do not predict the speed of the 34-class model. The final latency must come from real CoreS3 measurements.

## Gate

[训练与部署报告](P2_HAGRID34_TRAINING.md)记录了 224×224 的实测。不同输入分辨率的精度和速度需要单独训练并在同一批输入上测量。
