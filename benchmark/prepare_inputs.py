"""Split a single synthetic three-pose fixture and prepare one common input ZIP."""
from pathlib import Path
from sys import argv
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
INPUTS = ROOT / 'dist/benchmark/inputs'
INPUTS.mkdir(parents=True, exist_ok=True)
POSES = ('front', 'side', 'arm')

with Image.open(argv[1]) as original:
    triptych = original.convert('RGB')
    width, height = triptych.size
    for index, pose in enumerate(POSES):
        x0, x1 = round(index * width / 3), round((index + 1) * width / 3)
        frame = triptych.crop((x0 + 3, 0, x1 - 3, height))
        frame.resize((576, 864), Image.Resampling.LANCZOS).save(INPUTS / f'{pose}.png')

with Image.open(ROOT / 'dist/assets/field-tee-photo.png') as photo:
    photo = photo.convert('RGBA')
    plate = Image.new('RGB', photo.size, 'white')
    plate.paste(photo, mask=photo.getchannel('A'))
    plate.save(INPUTS / 'garment.png')

archive = ROOT / 'benchmark/fashn-benchmark-inputs.zip'
with ZipFile(archive, 'w', ZIP_DEFLATED) as zip_file:
    for path in sorted(INPUTS.glob('*.png')):
        zip_file.write(path, path.name)
print(archive)
