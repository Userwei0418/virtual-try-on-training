# 实时试衣镜

在 Chrome 打开 [本机试衣镜](http://127.0.0.1:8768/)，点击「打开摄像头」，让双肩、手肘和腰上方入镜。[任意上衣预览](http://127.0.0.1:8768/?garments=preview) 可从样衣库选择，也可导入 PNG 或 JPEG。

## 当前架构

V4.3.1 LiveMirror 异步生成 FASHN VTON v1.5 关键帧。M5 优先使用 MLX，也支持 PyTorch MPS。已有远程 CUDA worker 时可以显式连接。浏览器保留 720p 原视频，使用 MediaPipe 姿态、局部光流、RGBA 遮挡和前后关键帧过渡追踪衣服。30 FPS 是光流显示目标。独立 M5 回放实测显示 29.19 FPS，试衣更新平均 27.33 FPS，最慢五秒 22.60 FPS。

V6.0 样衣接口按图片哈希缓存服饰条件。浏览器复用姿态 Worker，以服饰会话隔离旧帧。严格符合纯色棚拍条件的图片使用快速去背，复杂背景走本机 BiRefNet。本机加载 Step-1250 并重启服务。前台 Chrome 720p 回放五次换衣共 0 张旧衣帧，上传选衣到上屏 5.42 秒，四次缓存换衣 4.15–4.65 秒。首帧 5.94 秒。显示均值 29.75 FPS、最慢五秒 29.2 FPS。神经更新最慢五秒 20.6 FPS。 [Chrome 实测](artifacts_archive/v60/m5-tops-reclaim-20261209/release/step1250-chrome-five-switches.json)

## M5 启动

命令在仓库根目录运行。使用项目的 `.venv`，本机须备齐固定 FASHN v1.5 源码 `.cache/fashn-src/src/fashn_vton`、基础权重与 DWPose `.cache/v4-fashn-weights`、Step-1250 权重 `artifacts_archive/v40/checkpoints/fashn_v15_fast_lora.safetensors`、样衣库 `data/garments_v60` 和 BiRefNet 模型 `.cache/v60/birefnet-lite.onnx`。Git 里程碑保存代码与获准评测证据，运行资源按已有来源在本机准备。基础权重和适配器的 SHA-256 见 [V6.0 规范](ALGORITHM_SPEC_V6_0_ANY_GARMENT.md)。

分别在终端执行以下命令，确认 8769 只运行一个 FASHN 进程。

```sh
.venv/bin/python -m http.server 8768 --bind 127.0.0.1 --directory dist
```

```sh
bash engine/run_local_tryon.sh serve 8769
curl -fsS http://127.0.0.1:8769/health
```

`serve` 使用本机 MLX、576×384、三步 Step-1250、Hybrid Official 条件和 512 MiB MLX 缓存上限。恢复 V4.3.1 配置时，先结束该端口现有进程，再执行 `bash engine/run_local_tryon.sh rollback 8769`。已存在可访问的 CUDA worker 时，可用 `.venv/bin/python -m engine.realtime_v30 --port 8769 --livemirror-standalone --remote-gpu-url http://127.0.0.1:8781` 连接。此命令只连接已有 worker。

## 本机回放与测试

上一轮留下了 1280×720 的本地 Y4M 样例 `.cache/v60/local-serving/half-body-flow-720p.y4m` 和棚拍上传图 `.cache/v60/upload-test.jpg`。使用原样例可比较同一相机流和同一商品的指标。运行回放前结束其他测试模型进程。

```sh
.venv/bin/python -m engine.bench_garment_switch_v60 --headful --catalog-only-switches \
  --clip .cache/v60/local-serving/half-body-flow-720p.y4m \
  --upload .cache/v60/upload-test.jpg --steady-seconds 40 \
  --output .cache/v60/chrome-switch.json
.venv/bin/python -m unittest engine.test_garments_v60 engine.test_livemirror_motion \
  training.test_teacher_v60_qc training.test_agnostic_v53
```

## V6.0 画质与训练证据

- 100 张原生 R1–R5 对照中，官方无灰遮罩改善 23 号袖型及 32 号印花。六张正常半身照上，官方配方通过 4/6，灰遮罩通过 3/6。Hybrid 默认 864×576、20 步、无灰遮罩，针对长袖外套换无袖启用轮廓擦除。MLX 对官方 PyTorch 的原始 ROI PSNR 中位数为 46.85 dB。最初的宽画面难例通过 1/6。夜间试验完成了 84 对逐样本质检，合格 25 对、拒绝 59 对。训练要求 50 对，实际更新 0 次。 [Teacher 汇总](artifacts_archive/v60/m5-tops-overnight-20261208/teacher-summary.json) [原生对照](artifacts_archive/v60/evaluations/teacher-native-reference/summary.json) · [难例](artifacts_archive/v60/evaluations/hybrid-official-wider/wider-comparison.jpg)
- Step-1250 在 18 件开发样衣上，四步和三步各通过 4/18。相对同一 Teacher 的 LPIPS 中位数分别为 0.1313 和 0.1568，耗时分别为 14.41 和 10.60 秒。 [开发集对照](artifacts_archive/v60/evaluations/hybrid-dev18/teacher-student-overview.jpg)
- M5 MLX BF16 的 rank-32 单次速度监督更新在 576×384 为 8.58 秒、2.96 GiB，在 864×576 为 26.04 秒、3.78 GiB。完整三步与感知损失的训练吞吐单独测量。 [训练实测](artifacts_archive/v60/evaluations/hybrid-dev18/smd-paired-summary.json)

- 36 对 M5 多衣继续训练完成 400 次更新。原生 LPIPS 最低的候选为 100 步，LPIPS 0.18017、ΔE00 7.572。本机加载 Step-1250，打开 0 件最终留出服饰，剩余 44 件封存。 [训练曲线](artifacts_archive/v60/m5-tops-reclaim-20261209/loss-curves.png) · [dev-18 评测](artifacts_archive/v60/m5-tops-reclaim-20261209/dev-comparison.json)

早期 PF-WarpTryOn-Lite 和单件山峰 T 恤训练的设计与盲测入口见 [V1.1 规范](ALGORITHM_SPEC_V1_1_PATCH.md)。本机多衣训练的标签、上线与留出验收见 [V6.0 规范](ALGORITHM_SPEC_V6_0_ANY_GARMENT.md)。
