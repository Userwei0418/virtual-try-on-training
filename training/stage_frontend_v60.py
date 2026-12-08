"""Build the V6.0 Chrome candidate separately from the active :8768 files."""

import argparse
from pathlib import Path
from shutil import copytree


def build(source, output, port):
    if output.resolve() == source.resolve() or output.resolve().is_relative_to(source.resolve()):
        raise ValueError("The candidate must be staged outside the active frontend")
    copytree(source, output, dirs_exist_ok=True)
    index = output / "index.html"
    html = index.read_text().replace('data-neural-version="v43"', 'data-neural-version="v60" data-garment-picker="enabled"')
    html = html.replace('data-neural-port="8769"', f'data-neural-port="{port}"')
    html = html.replace("127.0.0.1:8769", f"127.0.0.1:{port}")
    html = html.replace('<p>让示例上衣随身体移动，抬手横过胸前查看遮挡。</p>', '<p>选择样衣或上传一张上衣照片，打开摄像头实时试穿。</p>')
    html = html.replace("高画质实时试衣（FASHN 1.5 + 光流追帧）", "高画质实时试衣")
    index.write_text(html)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("dist"))
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--port", type=int, default=8772)
    args = p.parse_args()
    build(args.source, args.output, args.port)
