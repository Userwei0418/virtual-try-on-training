# FASHN VTON 对照

将本目录的 `fashn-benchmark-inputs.zip` 上传到 [Colab 笔记本](https://colab.research.google.com/drive/1sh93C-MBvR3K_chZUiWumJG6NF6IdIAk?hl=zh-cn) 的推理单元。它包含一个固定样衣和三张固定测试照。笔记本固定 FASHN VTON 1.5 代码版本、采样参数和随机种子。推理完成后下载 ZIP，交给 `build_report.py` 核对输入哈希并生成对照页。

在本机预览中打开 `/benchmark/mirror.html`，可重新测量镜子路径。输入与 Colab 相同，浏览器使用样衣原照片的透明通道，Colab 使用同一照片的白底 RGB 副本。三张测试照使用虚构人物。摄像头没有参与采集。

ImageGen 原始三联图存放在 `/Users/zhouwei5/.codex/generated_images/01a241df-0d67-7b02-8a37-504177879493/exec-6f26e8cd-2484-426c-aa79-a66e1f84f489.png`。用 `prepare_inputs.py` 切分并统一到 576 × 864。

<details><summary>三姿态原图生成提示词</summary>

Use case: photorealistic-natural. Make a panoramic, exactly three equal-width vertical panels side by side, like three consecutive views from a fixed webcam, with no margins, frames, gutters, captions, text, or graphics. Each panel must be independently usable as a portrait half-body test image. The exact same fully clothed fictional East Asian adult man in all three panels, natural short black hair, solid pale dusty-blue crew-neck short-sleeve T-shirt with realistically visible folds and no logo, dark plain trousers, simple warm light-gray indoor wall, evenly-lit neutral scene. Same camera, focal length, actor scale, distance, and camera height. Include whole head and both shoulders, waist and the entire raised hand within each panel, from above head to below hips. Center one actor per panel, with arms fully within that panel and comfortable lateral margins. LEFT: standing fully front-facing, both arms relaxed at sides. MIDDLE: the same person rotates torso and head about 35 degrees, clearly a moderate three-quarter side pose, still showing both shoulders, arms relaxed. RIGHT: the same person facing the camera, one bare forearm is raised naturally horizontally across the upper chest, hand visible around the opposite shoulder, other arm relaxed down, face fully visible. No accessories, no image filters, no unusual fingers or crossed extra limbs. Real candid mirror-test photography, realistic detailed fabric, camera exposure, and hands. Do not use a real person's identity.

</details>
