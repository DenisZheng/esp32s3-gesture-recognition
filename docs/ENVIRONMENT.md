# 34 类复现环境

[训练记录](P2_HAGRID34_TRAINING.md)实测为 RTX 4080、Python 3.10.13、PyTorch 2.2.0、torchvision 0.17.0、CUDA 12.1、NumPy 1.24.4、OpenCV 4.11.0.86、Ultralytics 8.4.0。上游代码版本见 [upstreams.lock.json](../upstreams.lock.json)。

## Linux Docker

以下为准备步骤，需要独立的 NVIDIA Docker 环境。构建和拉取代码需要网络，脚本不下载 HaGRID 数据。

```bash
bash scripts/p2_docker_host.sh build
bash scripts/p2_docker_host.sh source
bash scripts/p2_docker_host.sh doctor
bash scripts/p2_docker_host.sh smoke
```

- [P2 Dockerfile](../docker/Dockerfile.p2-espdet-cu121)自动应用[加载补丁](P2_ULTRALYTICS_PATCH.md)。新环境先检查自定义检测头能否完成 34 类合成图前向和反向。脚本的 `gpu` 子命令专门断言 GTX 1060 的 `sm_61`；RTX 4080 用容器内的 `python -m scripts.p2_cuda_probe run`。
- 以上命令只准备环境。训练前让容器可读原图、标注及软链接目标，持久化 `data/` 和 `runs/`。包装脚本默认只挂载仓库。原图在仓库外时，另行只读挂载并保持路径一致。记录实际镜像 ID、GPU、共享内存和可用磁盘。
- 进入训练容器后按[训练手册](P2_HAGRID34_TRAINING.md)执行。若用独立虚拟环境，见[主机安装说明](P2_HOST_SETUP.md)。本机无 GPU 也能运行合成单元测试。
- P3 使用 `bash scripts/p3_docker_host.sh build` 构建派生镜像，额外安装 ONNX 1.17.0、onnxsim 0.4.36、ONNX Runtime 1.19.2。容器内执行 `python -m scripts.p3_eval`，导出和对照仍需同一版 ESP-Detection。

## 部署环境

量化在独立的 ESP-PPQ 工程执行，目标为 ESP32-S3 纯 W8A8。板卡为 M5Stack CoreS3，参考工具链为 ESP-IDF 5.4.4、ESP-DL v3.3.14。记录实际解析的依赖、BSP、模型 SHA256、摄像头配置和固件哈希。见[板端记录](../firmware/README.md)。
