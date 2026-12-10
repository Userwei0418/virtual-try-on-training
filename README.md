# 实时试衣镜

在 Chrome 打开 [本机试衣镜](http://127.0.0.1:8768/)，点击「打开摄像头」，让双肩、手肘和腰上方入镜。[任意上衣预览](http://127.0.0.1:8768/?garments=preview) 可从样衣库选择，也可导入 PNG 或 JPEG。

- **技术研究报告（答辩归档）**：[M5 零云卡端侧任意衣实时试穿技术研究报告](docs/research-report-v6/RESEARCH_REPORT_M5_VTON.md)
- **交互式演示页（离线单文件 HTML）**：[defense_deck_m5_vton.html](docs/research-report-v6/defense_deck_m5_vton.html)

## 当前架构

V4.3.1 LiveMirror 异步生成 FASHN VTON v1.5 关键帧。M5 优先使用 MLX，也支持 PyTorch MPS。已有远程 CUDA worker 时可以显式连接。浏览器保留 720p 原视频，使用 MediaPipe 姿态、局部光流、RGBA 遮挡和前后关键帧过渡追踪衣服。30 FPS 是光流显示目标。独立 M5 回放实测显示 29.19 FPS，试衣更新平均 27.33 FPS，最慢五秒 22.60 FPS。

V6.0 样衣接口按图片哈希缓存服饰条件。浏览器复用姿态 Worker，以服饰会话隔离旧帧。严格符合纯色棚拍条件的图片使用快速去背，复杂背景走本机 BiRefNet。本机快速模式加载 Update-400。前台 Chrome 720p 回放中，首个神经关键帧 6.77 秒，稳态关键帧间隔中位 8.04 秒。一次上传换衣 5.67 秒，四次样衣库切换 5.72–8.54 秒，旧衣帧 0。显示平均 29.13 FPS，最慢五秒 27.8 FPS。有效试衣更新平均 24.19 FPS，最慢五秒 21.6 FPS。 [Chrome 实测](artifacts_archive/v60/evaluations/dual-adapters/release/candidate-chrome-five-switches.json)

## M5 启动

命令在仓库根目录运行。使用项目的 `.venv`，本机须备齐固定 FASHN v1.5 源码 `.cache/fashn-src/src/fashn_vton`、基础权重与 DWPose `.cache/v4-fashn-weights`、Step-1250 权重 `artifacts_archive/v40/checkpoints/fashn_v15_fast_lora.safetensors`、样衣库 `data/garments_v60` 和 BiRefNet 模型 `.cache/v60/birefnet-lite.onnx`。Git 里程碑保存代码与获准评测证据，运行资源按已有来源在本机准备。基础权重和适配器的 SHA-256 见 [V6.0 规范](ALGORITHM_SPEC_V6_0_ANY_GARMENT.md)。

分别在终端执行以下命令，确认 8769 只运行一个 FASHN 进程。

```sh
.venv/bin/python -m http.server 8768 --bind 127.0.0.1 --directory dist
```

```sh
bash engine/run_local_tryon.sh --fast-canvas 8769
curl -fsS http://127.0.0.1:8769/health
```

`serve` 和 `--fast-canvas` 默认从 [已签核的 Update-400 权重](artifacts_archive/v60/checkpoints/fashn_v15_fast_lora_m5_576x384.safetensors) 加载 576×384、RoPE 1.5、三步 MLX，设 512 MiB MLX 缓存上限并保留下摆取景。`--native` 加载 Step-1250、864×576、RoPE 1.0。先结束当前后端再用 `--rollback` 恢复 Step-1250 快速模式。旧版 V4.3.1 启动入口为 `rollback`。

用户根据 20 对匿名视觉比对的 15 胜、1 负、4 平和零脸部覆盖批准 400 步。直接拿平铺商品图与穿着衣片计算 LPIPS，缺少位置与遮挡对齐，可能把画在餐桌或头盔上的衣料当作保真。blind-04 保护了餐盘与餐桌，但衣料 LPIPS 从 0.56506 升到 0.67101。blind-06 消除了两道假腰线，视觉与衣料 LPIPS 同向改善，0.55646 降到 0.50164。因此相对旧线上配置的未对齐衣料 LPIPS 仍保留为诊断，发布由此次人工视觉签核放行。同一组 18 件开发服饰及 Teacher 参考上的原始画面 LPIPS 从 0.38636 降至 0.32615，下降 15.6%。该前后比较包含 RoPE 和下摆取景的变化。两边都用 RoPE 1.5 的盲测中，衣料 LPIPS 从 0.60862 降至 0.59310。 [匿名视觉复核](artifacts_archive/v60/evaluations/dual-adapters/blind/visual-review.json) · [签核记录](artifacts_archive/v60/evaluations/dual-adapters/manual-promotion.json)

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

## V6.1 M5 实时性实验

:8768 与 :8769 已恢复 Update-400 默认配置。V6.1 三轮前台 Chrome 720p 回放均完成一次上传和四次样衣库切换，旧衣帧合计 0，关键帧脸部 alpha 为 0。三轮中有效更新最慢五秒最高为 20.6 FPS，目标为 24.0 FPS。测量期间仍有系统换页，单轮最多换出 2.02 GiB。V6.1 候选保持实验入口。

停止当前后端后，`engine/run_local_tryon.sh --v61-test` 可复现单子进程 FP16 候选。它使用同一 Update-400、576×384、RoPE 1.5、三步和 512 MiB 缓存。默认快速模式仍使用 Update-400，原生模式和 Step-1250 回退入口继续可用。[完整 V6.1 回执](artifacts_archive/v60/evaluations/v61-speed/release-decision.json) · [基线计时](artifacts_archive/v60/evaluations/v61-speed/baseline-profile.json)

## V6.1.1 共享内存与追帧验证

正式入口继续运行 Update-400 FP16。V6.1.1 的 CoreML GPU YOLOX 与完整 INT8 组合通过 dev-18。四轮前台 Chrome 720p 回放中，有效试衣最慢五秒最高为 12.8 FPS，最快样衣库换衣 4.07 秒，发布门槛仍有缺口。四轮合计 20 次换衣，旧衣帧 0，关键帧脸部 alpha 0。

`engine/run_local_tryon.sh --v611-test` 是实验入口，使用共享内存、后台解析对齐、CoreML GPU YOLOX 和 INT8 组合。启动前先停止当前后端。可用 `--fp16` 恢复正式 Update-400。原生和回滚入口仍可用。[完整验收回执](artifacts_archive/v60/evaluations/v611-speed/release-decision.json)

## V6.1.2 前台 Chrome 验收

正式入口保留 Update-400 FP16。 V6.1.2 完成 20 次前台 720p 换衣。旧衣帧、脸部 alpha 和服务端主动淘汰帧均为 0。有效试衣最慢五秒最高 21.8 FPS，最快样衣库换衣 4.00 秒。关闭 MLX 编译后，Eager INT8 三步 MMDiT 在 dev-18 的中位数为 3.32 秒。

使用 `--v612-test` 可以复现候选，先停止现有 :8769。通过 `VTON_MLX_YIELD_BLOCKS`、`VTON_KEYFRAME_PROCESS` 和 `VTON_PARSER_UTILITY` 可复现各组。正式 FP16、原生和回退入口为 `--fp16`、`--native` 和 `--rollback`。[完整验收](artifacts_archive/v60/evaluations/v612-speed/release-decision.json)

## V6.1.3 M5 前台 Chrome 验收

正式快速模式继续保持 Update-400 FP16，通过 `--v613-test` 可直接启用纯 8 位 `uint8` 双线程保序追帧 + 单进程 Eager INT8（`1.00 GiB` 活跃显存）+ CoreML GPU YOLOX（`63 ms`）+ `128 MiB` 缓存上限候选（`tracking_alpha16` 默认关闭，`dev-18` 最低 PSNR `60.62 dB`、配对 LPIPS `0.001251`）。

在低外部换页干扰窗口下，纯 8 位 `single-yield4` 前台 Chrome 720p 实测显示 **29.85 / 29.0 FPS**、有效试衣更新 **28.54 / 25.8 FPS**（越过 24.0 FPS 目标），五次连续换衣稳定在 **4.25–4.68 秒**，旧衣帧、脸部 alpha 与淘汰帧均为 0。单轮复核期间因外部并行任务触发整机高换页（换入 1.39 GiB / 换出 2.22 GiB），采样受系统换页拉长至 7.12–8.61 秒，故暂保留 `--v613-test` 候选与全部真实回执供低负载切换或 V7.0 画质升级衔接。24 件留出服饰继续封存，41 项单元测试通过。 [V6.1.3 完整验收](artifacts_archive/v60/evaluations/v613-speed/release-decision.json) · [纯 8 位 single-yield4 实测](artifacts_archive/v60/evaluations/v613-speed/single-yield4.json) · [单轮换页复核回执](artifacts_archive/v60/evaluations/v613-release/release-decision.json) · [像素核验](artifacts_archive/v60/evaluations/v613-speed/tracking-coverage16-parity.json)

## V7.0-A.3 本机高清试衣

[打开本机试衣镜](http://127.0.0.1:8768/?garments=preview)。默认快速配置使用原像素 720p ROI 和叠加画布、五段肩臂随动、局部旧袖擦除和桌面胸肩姿态，沿用本机单进程 Eager INT8。使用 `engine/run_local_tryon.sh --v6-fp16` 可恢复 V6，`--rollback` 可恢复旧快画布 Step-1250。

实时追踪直接发送 320×180 RGB，原生高清 ROI 只在首次连接及之后每 320 ms 抓拍。服务端仅用高清抓拍生成关键帧，跟踪使用局部 8 位图层并返回原生 720p 坐标。实时换衣每个关键帧只执行一次三步扩散。[体验规范](ALGORITHM_SPEC_V7_0_EXPERIENCE.md)

半身使用官方居中构图。桌面近景从真实相机画面取得更宽的左右背景，按肩宽确定画布底部延拓。领口和下摆使用生成图与 Alpha 合成，亮度校准采用统一增益。实时路径的反预乘仅查询半透明边缘。[体验规范](ALGORITHM_SPEC_V7_0_EXPERIENCE.md)

同帧复验中，桌面白领区域残留亮色像素较 A.2 减少 27.5%，半身仍有模型生成的棕色腰部过渡。A.3 沿用 A.2 的 720p 追帧和编码实现，回执含原始生成与最终合成对照。[A.3 发布回执](artifacts_archive/v70/evaluations/v70a3/release.json)

<!-- v70b-overnight:start -->
## V7.0-B 夜间扩量与快速画布专精

桌面领口复验保留 1,413 个源图亮色像素，原始生成图对应区域为 985 个，脸部 alpha 为 0。

从 324 个训练服饰中编排了 116 对独立来源候选。Teacher 完成 116 对，新增合格 12 对，连同 36 对旧轨迹共 48 对。本轮实际完成 0 个续训更新。

本机试衣镜当前使用 Update-400。24 件封存服饰访问量为 0，夜间全程使用本机 M5 和 CPU。

[发布回执](artifacts_archive/v70/m5-v70b-overnight/release.json)
<!-- v70b-overnight:end -->

<!-- v71-batch80:start -->
## V7.1 U1 Pro 难例与 Mac Studio 训练包

人工签核的 13 对样本经双眼和鼻尖重新配准后全部入库。新增 80 对候选经 U1 Pro 生成与 Flash 五项审图，合格 49 对。训练包合计 110 对，含 48 对 FASHN 原生轨迹及 62 对 U1 Pro 终点监督。达到 110 对的备包目标。

两种监督均提供 864×576 和 576×384 画布的条件与身份保护。训练待视觉签核后启动。开发集与封存集按来源组、SHA-256 和感知哈希核验，封存服饰图像读取数为 0。

[训练包与复验命令](artifacts_archive/v71/mac-studio/README.md) · [训练集清单](artifacts_archive/v71/mac-studio/MANIFEST.json) · [种子复核](artifacts_archive/v71/seeds/seed-audit.json) · [80 对审图回执](artifacts_archive/v71/u1pro-batch80/batch-summary.json)
<!-- v71-batch80:end -->
