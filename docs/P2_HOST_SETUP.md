# 34 类主机准备：独立 Python 环境

推荐先看 [Docker 训练环境](ENVIRONMENT.md)。以下是 Linux 或 WSL2 备用安装方法，需在独立虚拟环境中验证。

## Recommended hardware and operating system

For a Windows workstation with an NVIDIA GPU, prefer **WSL2 Ubuntu 22.04 + Python 3.10 virtualenv**. Native Linux with NVIDIA CUDA is equally suitable. If the local GPU is missing or its VRAM is too small, use a rented GPU Linux machine. Around **8 GiB of GPU VRAM or more** is a useful starting point, not a proven minimum; actual ESPDet-Pico memory use must be measured with small batches. macOS Apple Silicon MPS is an experimental alternative, not the primary validated training stack.

You do **not** need to install ESP-IDF, connect the CoreS3, or flash the board for PC model training. A PyTorch CUDA wheel includes the matching CUDA runtime libraries, but your **NVIDIA host driver** still must support it.

## Check the plan without Torch or network

From the repository root:

    python3 -m scripts.p2_host_doctor plan
    python3 -m scripts.p2_graph_smoke plan

Both are offline and neither reads human images nor creates weights.

## Windows WSL2 first-time setup

In an elevated Windows PowerShell terminal (skip if WSL already exists):

    wsl --install -d Ubuntu-22.04

Then in an Ubuntu terminal:

    nvidia-smi
    sudo apt update
    sudo apt install -y git python3.10 python3.10-venv python3-pip
    cd ~
    git clone https://github.com/DenisZheng/esp32s3-gesture-recognition.git
    cd esp32s3-gesture-recognition
    python3.10 -m venv .venv
    source .venv/bin/activate
    python -m pip install -U pip wheel setuptools

If `nvidia-smi` fails inside WSL, configure the supported **Windows** NVIDIA WSL driver first; do not install a conflicting Linux display driver in WSL. If the machine has no NVIDIA GPU, a cloud GPU or **CPU-only synthetic** model compatibility check is still possible.

## Python candidate dependencies

The pinned ESP-Detection upstream [requirements.txt](https://github.com/espressif/esp-detection/blob/28de5902a357d99dd9a5db0f52905255641c5a78/requirements.txt) specifies `torch==2.2.0` and `torchvision==0.17.0`, but **`ultralytics>=8.3.112` is too loose**. Both Ultralytics `v8.3.112` and `v8.3.250` have `Detect(nc, ch)` without the `reg_max` constructor parameter used by our pinned ESPDet head, whereas [v8.4.0](https://github.com/ultralytics/ultralytics/blob/v8.4.0/ultralytics/nn/modules/head.py) exposes it. **8.4.0 is a source-audited compatibility candidate, not yet evidence of full runtime compatibility or correct training loss.**

The repository's [candidate constraints](../requirements/p2-candidate-constraints.txt) are NOT final lockfile evidence until actual graph/backprop passes. For Linux/WSL NVIDIA with a compatible driver, PyTorch's [official previous version installation guide](https://pytorch.org/get-started/previous-versions/) documents its CUDA 12.1 wheels:

    python -m pip install numpy==1.24.4
    python -m pip install torch==2.2.0 torchvision==0.17.0 \
      --index-url https://download.pytorch.org/whl/cu121
    python -m pip install -c requirements/p2-candidate-constraints.txt \
      ultralytics==8.4.0 opencv-python==4.11.0.86
    python -m pip check
    python scripts/apply_ultralytics_patch.py

For a **CPU-only compatibility smoke**, use `https://download.pytorch.org/whl/cpu` instead of the CUDA 12.1 index. Never confuse a CPU-only PyTorch install with a CUDA training-ready host.

If your driver/newer graphics card needs a newer Torch/CUDA wheel, do not silently replace the exact candidate version. Record the incompatibility and review an alternative dependency set through a separate PR.

## Fetch only pinned ESPDet source

    python scripts/fetch_upstreams.py --id esp-detection

The command checks out Git commit `28de5902a357d99dd9a5db0f52905255641c5a78` under ignored `external/esp-detection/`. It downloads source code, **not HaGRID or pretrained model weights**. Note the [ESP-Detection/Ultralytics license obligations](THIRD_PARTY.md) before commercial deployment.

## 34 类模型检查

    python -m scripts.p2_host_doctor check --strict --require-cuda
    python -m scripts.p2_graph_smoke run --device cuda

仅检查 CPU 时省略 `--require-cuda` 并指定 `--device cpu`。脚本核对源码、包、`reg_max` 和设备。随机输入为 `[1,3,224,224]`，三个尺度的框和类别通道合计 38。只执行合成目标的反向传播和 SGD 步骤，不用真实数据，不保存模型。

If the actual compatibility smoke fails, stop here and diagnose before installing or training on a GPU. A green offline unit test cannot substitute for the real Torch/Ultralytics source build.

Once your host passes, keep version evidence **locally, ignored by Git**:

    mkdir -p runs/p2-host
    python -m pip freeze > runs/p2-host/pip-freeze.txt
    python -m pip check

## 正式训练和历史对照

在实际训练环境中完成[数据签核](P2_HAGRID34_TRAINING.md)，记录软件版本、配置和模型哈希。真实 34 类训练环境见 [upstreams.lock.json](../upstreams.lock.json)。

[2026-10-21 的 CPU 工作流](https://github.com/DenisZheng/esp32s3-gesture-recognition/actions/runs/39523052733)是旧模型历史记录，曾观察到 42 个分类头参数张量获得有限梯度。手动工作流现已切换为 34 类，旧日志不作为本次图检查结果。


## Existing Linux/GTX1060 with prior SCRFD Docker deployment — use this instead of WSL2

GTX 1060 6 GiB 的独立 Docker 环境见[备用主机说明](P2_GTX1060_DOCKER.md)，不要修改或复用 SCRFD 训练镜像。
