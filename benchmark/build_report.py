"""Verify local and Colab results, then build the static visual comparison."""
from hashlib import sha256
from html import escape
from pathlib import Path
import json
from sys import argv
from zipfile import ZipFile

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / 'dist/benchmark'
RESULTS = PAGE / 'results'
POSES = {'front': '正面', 'side': '侧身', 'arm': '抬手遮挡'}
OBSERVATIONS = {
    'front': '试衣镜在领口和肩部露出原蓝衫。FASHN 的领口、袖口和下摆连续，保留了橙色山峰图案。',
    'side': '试衣镜下摆明显缩短，蓝衫仍露出一大片。FASHN 的衣身和褶皱沿转身方向延伸。',
    'arm': '试衣镜的前臂边缘能看到半透明重影。FASHN 让前臂自然盖住一部分印花，袖口也接得更完整。',
}
NOTEBOOK = 'https://colab.research.google.com/drive/1sh93C-MBvR3K_chZUiWumJG6NF6IdIAk?hl=zh-cn'
mirror = json.loads((RESULTS / 'mirror-timings.json').read_text())
with ZipFile(argv[1]) as archive:
    model = json.loads(archive.read('fashn-timings.json'))
    for filename in (*(f'{pose}.png' for pose in POSES), 'garment.png'):
        local_hash = sha256((PAGE / 'inputs' / filename).read_bytes()).hexdigest()
        if local_hash != model['input_sha256'][filename]:
            raise ValueError(f'Colab 中的输入不同：{filename}')
    for pose in POSES:
        output_path = RESULTS / f'fashn-{pose}.png'
        output_path.write_bytes(archive.read(f'{pose}.png'))
        with Image.open(output_path) as output:
            if list(output.size) != model['rows'][pose]['size']:
                raise ValueError(f'Colab 输出尺寸不同：{pose}')
            output.verify()
(RESULTS / 'fashn-timings.json').write_text(json.dumps(model, indent=2))

def picture(path, title, timing):
    return (
        f'<figure><figcaption>{title} <span>{timing}</span></figcaption>'
        f'<a href="{path}" target="_blank" rel="noopener" aria-label="放大{title}">'
        f'<img src="{path}" alt="{title}" loading="lazy"></a></figure>'
    )

rows = []
for pose, label in POSES.items():
    imgs = [
        picture(f'inputs/{pose}.png', '输入原图', '576 × 864'),
        picture(f'results/mirror-{pose}.png', 'Chrome 试衣镜', f'{mirror["rows"][pose]["ms"]:.1f} ms'),
        picture(f'results/fashn-{pose}.png', 'FASHN VTON', f'{model["rows"][pose]["seconds"]:.2f} s'),
    ]
    rows.append(
        f'<section aria-labelledby="{pose}"><h2 id="{pose}">{label}</h2>'
        f'<div class="row">{"".join(imgs)}</div><p>{OBSERVATIONS[pose]}</p></section>'
    )
gpu = escape(model['gpu'])
browser_gpu = 'Apple M5' if 'Apple M5' in (mirror.get('gpu') or '') else escape(mirror.get('gpu') or '本机 GPU')
browser_version = escape(mirror['user_agent'].split('Chrome/', 1)[1].split('.', 1)[0])
fashn_median = model["median_seconds"]
mirror_median = mirror["median_ms"]
step_count = model['settings']['num_timesteps']
size = model['rows']['front']['size']
css = (PAGE / 'compare.css').read_text()
document = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>试衣对照 · 浏览器实时镜与 FASHN VTON</title>
<style>{css}</style>
</head>
<body><main>
<header>
<div>
<nav><a href="../">试衣镜</a><a href="{NOTEBOOK}">Colab 笔记本</a></nav>
<h1>同一件上衣，三种姿态</h1>
<p>固定样衣和输入，比较衣料质感、侧身贴合与抬手遮挡。点击任意结果查看原图。</p>
<div class="metrics">
<div><strong>{mirror_median:.1f} ms</strong><span>试衣镜 · 本机 Chrome {browser_version} / {browser_gpu}</span></div>
<div><strong>{fashn_median:.2f} s</strong><span>FASHN VTON 1.5 · Colab / {gpu}</span></div>
</div>
</div>
<figure class="sample">
<a href="inputs/garment.png" target="_blank" rel="noopener"><img src="inputs/garment.png" alt="本次两种方案共用的石墨灰示例上衣"></a>
<figcaption>共用样衣</figcaption>
</figure>
</header>
{"".join(rows)}
<footer>
<h2>计时口径</h2>
<p>三张合成测试照，三帧各测一次，各预热一次。浏览器计时包含姿态、人体分割和 WebGL 合成及像素读回。摄像头模式复用异步更新的姿态与分割结果。FASHN 计时包含模型预处理、{step_count} 步推理及 GPU 同步，不含上传、下载、首次加载与保存文件。FASHN 原图输出 {size[0]} × {size[1]}。顶部为逐帧中位数。</p>
<p>Colab 安装和下载 {model["setup_seconds"]:.1f} s，模型加载 {model["init_seconds"]:.1f} s，首次预热 {model["warmup_seconds"]:.2f} s。Chrome 加载 {mirror["load_ms"]:.0f} ms，首次预热 {mirror["warmup_ms"]:.0f} ms。</p>
<p><a href="results/mirror-timings.json">浏览器计时记录</a> <a href="results/fashn-timings.json">Colab 计时与输入哈希</a></p>
</footer>
</main></body></html>"""
(PAGE / 'index.html').write_text(document)

preview = Image.new('RGB', (648, 522), '#151c19')
pen = ImageDraw.Draw(preview)
font_path = '/System/Library/Fonts/Hiragino Sans GB.ttc'
title_font = ImageFont.truetype(font_path, 21)
label_font = ImageFont.truetype(font_path, 16)
pen.text((18, 9), '抬手遮挡', font=title_font, fill='#eef1e9')
for column, (name, label) in enumerate([
    ('mirror', f'Chrome 试衣镜  {mirror["rows"]["arm"]["ms"]:.1f} ms'),
    ('fashn', f'FASHN VTON  {model["rows"]["arm"]["seconds"]:.2f} s'),
]):
    left = 18 + column * 312
    pen.text((left, 40), label, font=label_font, fill='#bde8a1')
    with Image.open(RESULTS / f'{name}-arm.png') as photo:
        aligned = ImageOps.pad(photo.convert('RGB'), (300, 450), Image.Resampling.LANCZOS, color='#151c19')
        preview.paste(aligned, (left, 62))
preview.save(PAGE / 'arm-comparison.jpg', quality=92, optimize=True)
print(f'Chrome {mirror_median:.1f} ms, {gpu} {fashn_median:.2f} s')
