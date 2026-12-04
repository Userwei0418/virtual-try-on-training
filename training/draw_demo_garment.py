"""Draw the original example tee texture at the anchor layout used by geometry.js."""

from pathlib import Path
from random import Random

from PIL import Image, ImageDraw, ImageFont


WIDTH, HEIGHT = 900, 820
outline = [
    (348, 68), (299, 87), (247, 109), (173, 150), (55, 228),
    (135, 365), (225, 310), (213, 490), (209, 646), (214, 751),
    (317, 768), (450, 773), (583, 768), (686, 751), (691, 646),
    (687, 490), (675, 310), (765, 365), (845, 228), (727, 150),
    (653, 109), (601, 87), (552, 68), (525, 105), (491, 128),
    (450, 134), (409, 128), (375, 105),
]
mask = Image.new("L", (WIDTH, HEIGHT))
ImageDraw.Draw(mask).polygon(outline, fill=255)
rng = Random(44)
data = []
for y in range(HEIGHT):
    for x in range(WIDTH):
        center_light = 14 * (1 - abs(x - 460) / 500)
        weave = (x % 3 == 0) * 1.2 + (y % 4 == 0) * .8
        variation = int(center_light + weave + rng.gauss(0, 2.2) - y / 139)
        data.append((44 + variation, 50 + variation, 48 + variation))
image = Image.new("RGB", (WIDTH, HEIGHT))
image.putdata(data)
draw = ImageDraw.Draw(image)
draw.line(outline + [outline[0]], width=5, fill=(43, 47, 44), joint="curve")
draw.line([(350, 79), (378, 116), (415, 140), (450, 146), (485, 140), (522, 116), (550, 79)],
          width=9, fill=(66, 71, 64), joint="curve")
for seam in [[(62, 237), (136, 355)], [(838, 237), (764, 355)],
             [(219, 740), (317, 756), (450, 761), (583, 756), (681, 740)],
             [(245, 124), (225, 310)], [(655, 124), (675, 310)]]:
    draw.line(seam, width=3, fill=(75, 81, 74), joint="curve")
orange = (239, 154, 101)
draw.polygon([(336, 320), (407, 235), (442, 273), (477, 246), (564, 320)], fill=orange)
draw.polygon([(376, 320), (408, 283), (442, 320)], fill=(50, 56, 52))
draw.line([(339, 333), (561, 333)], fill=orange, width=3)
font_paths = [Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf"), Path("/System/Library/Fonts/Helvetica.ttc")]
font_path = next((path for path in font_paths if path.exists()), None)
font = ImageFont.truetype(str(font_path), 24) if font_path else ImageFont.load_default()
draw.text((450, 359), "F I E L D   S T U D I O", anchor="mm", font=font, fill=(223, 222, 201))
image.putalpha(mask)
directory = Path(__file__).resolve().parent.parent / "dist" / "assets"
image.save(directory / "field-tee.png", optimize=True)
