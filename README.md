# 实时试衣镜

在 Chrome 打开本机地址 `http://127.0.0.1:8768/`。页面默认播放示范动作，点击「打开摄像头」后由 Chrome 请求设备权限。让双肩和腰部入镜，把手抬到胸前，再切换「手臂遮挡」对照。

## 重启本机预览

在本目录运行 `python3 -m http.server 8768 --bind 127.0.0.1 --directory dist`。服务只监听本机。姿态和分割模型、上衣纹理、遮挡模型都由本机静态文件提供。摄像头只提供视频轨道，代码没有上传、录制或保存摄像头画面的路径。

## 训练和实现

- [Colab 训练笔记本](https://colab.research.google.com/drive/1nfjZpmQGlqPtUqgVkeDSX3v0lETrOa_8?hl=zh-cn)
- `training/train_occlusion.py` 在 Colab CPU 训练一个 81 参数的前景手臂分类器，用 18,000 个合成手臂片段训练，5,000 个独立合成片段测试。测试集准确率 94.70%，F1 为 0.9361。这不是摄像头实景准确率。
- `dist/assets/occlusion-model.json` 是 Colab 导出的模型，由前端直接做前向计算。MediaPipe 在后台线程提供人体姿态和裸露皮肤分割，WebGL 绘制服饰网格，Canvas 完成像素合成。跟踪器与分割来自 Google 的预训练模型。
- 当前体验面向单人上半身、正面和小幅侧身。裸露的手臂和手部由分割辅助，长袖遮挡、快速转身和布料垂坠仍需实景验证。
- 当前上衣是内置 ImageGen 生成的照片纹理，保留透明边缘。实拍模式从摄像头衣物区域提取褶皱的亮暗，并用分割蒙版柔化衣领、侧边和下摆。旧版纹理仍可通过 `training/draw_demo_garment.py` 重新生成。

## 样衣贴图

`dist/assets/field-tee-photo.png`，使用内置 ImageGen，以旧版上衣为参考。

~~~text
Use case: sketch-to-render. Edit target is the attached flat T-shirt diagram, used as the silhouette and graphic placement reference. Turn it into a premium, physically photographed flat-lay clothing cutout for a webcam try-on texture. Straight-on overhead, fully visible, centered, both sleeve cuffs and full hem visible, symmetrical geometry, preserve the broad sleeve angle, neckline and sides closely to the reference. Only one real graphite-charcoal heavy cotton crew-neck short-sleeved shirt, with visible cotton knit, genuine stitched seams and ribbed collar, subtle soft folds under sleeves and near the hem, restrained fabric sheen, and a small warm rust-orange twin mountain chest print. Use soft neutral diffuse studio lighting with detail across the dark fabric. Transparent background and true alpha, no drop shadow outside the edge, no hanger, no model, no hands, no other props, no watermark. Do not place any typography on the shirt. This is a physical product photograph with fine textile texture.
~~~

## PF-WarpTryOn-Lite 实时神经试衣

[六姿态盲测页](http://127.0.0.1:8768/benchmark/neural.html)会根据落盘结果显示原图、旧版 2D 网格、学生模型和 FASHN Teacher。待训练或待生成图标识对应的空缺。原 FASHN 对照页仍可访问。

训练入口位于 `training/colab_job.py`。[V1.1](ALGORITHM_SPEC_V1_1_PATCH.md) 先核对照片级源池、六张盲测隔离及实际 GPU，支持 H100、A100 和 L4。Stage 1 每批通过 Git LFS 保存配对和 QC，Stage 2 跑 15 轮稠密流预热和 60 轮联合训练，每 10 轮同步 Phase B 状态。训练结束后导出已融合 BatchNorm 的 MPS FP16 权重。

本机安装并登录官方 Colab CLI 后，可运行 `.venv/bin/python -m training.launch_colab`。运行记录写入 `runs/v11-*` 分支。本机 Colab Monitor 可用 `--log-dir .cache/colab-monitor-logs` 读取训练日志。

本机服务入口是 `engine/realtime_server.py`，监听 `127.0.0.1:8769`。Chrome 只发送当前上半身裁切和姿态点，通过独立视图比较原画面、旧版网格、神经试衣。服务使用已导出的 `artifacts_archive/checkpoints/pf_warptryon_m5_fp16.safetensors` 作为默认权重。如果权重缺失，神经试衣会显示等待状态。正式权重进入本机后执行 `engine/evaluate_student.py` 生成静态和 90 帧验收产物，再实测 Chrome 摄像头端到端帧率。

V1.1 的六姿态页面和 90 帧指标可用 `.venv/bin/python -m engine.evaluate_student --clip artifacts_archive/datasets/sources/temporal_persp_90f --publish-dir dist/benchmark/v11` 生成。

训练素材来源、种子、笔记本、实际 GPU 预检和 SHA-256 清单见 `artifacts_archive/`。V1.1 使用照片级主池及透视 CG 补充，并保留六张独立盲测照。早期正交 CG 已在数据清单标记为 `deprecated_ortho_cg`。未训练骨架的参数布局和 WebSocket 性能测试单独保存。

克隆仓库或切换到训练分支后，在仓库目录运行 `git lfs install --local` 和 `git lfs pull`。运行 `python3.12 -m training.archive --restore-sources` 恢复源帧并核对归档 SHA-256。带 Teacher 数据的训练分支可使用安装了 `zstandard` 的环境运行 `python -m training.repo_sync`，一并恢复 QC 前后的 Teacher 数据。
