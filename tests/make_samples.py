"""Create sample images: fake screenshots with text, plus real photos copied from macOS with neutral names.

Usage: python tests/make_samples.py <output_dir>
"""
import shutil
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SCREENSHOTS = {
    "Screenshot invoice.png": "INVOICE #4821\nAcme Hosting Ltd\nTotal due: $1,249.00\nDue date: 15 January 2027",
    "Screenshot error.png": "Traceback (most recent call last):\n  File \"app.py\", line 3\nModuleNotFoundError: No module named 'pandas'",
    "Screenshot chat.png": "Priya: Meeting moved to Thursday 3pm\nin the Orion room. Bring the slides!",
    "Screenshot wifi.png": "Network: CoffeeHouse_Guest\nPassword: espresso2027",
}

# Real photos that ship with macOS. Renamed so a match can only come from CLIP, not the filename.
PHOTOS = {
    "IMG_0001.heic": "/Library/User Pictures/Animals/Penguin.heic",
    "IMG_0002.heic": "/Library/User Pictures/Instruments/Guitar.heic",
    "IMG_0003.heic": "/Library/User Pictures/Flowers/Sunflower.heic",
    "IMG_0004.heic": "/Library/User Pictures/Animals/Zebra.heic",
    "IMG_0005.heic": "/Library/User Pictures/Instruments/Piano.heic",
}


def _font(size):
    for f in ("/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/SFNS.ttf",
              "/Library/Fonts/Arial Unicode.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


def make(out: Path) -> dict[str, str]:
    out.mkdir(parents=True, exist_ok=True)
    made = {}
    font = _font(30)
    for name, text in SCREENSHOTS.items():
        img = Image.new("RGB", (1100, 320), (250, 250, 250))
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, 1100, 36], fill=(225, 225, 228))  # fake window title bar
        for i, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
            d.ellipse([14 + i * 22, 11, 28 + i * 22, 25], fill=c)
        d.multiline_text((40, 70), text, fill=(20, 20, 20), font=font, spacing=14)
        img.save(out / name)
        made[name] = text
    for name, src in PHOTOS.items():
        if Path(src).exists():
            shutil.copy(src, out / name)
            made[name] = src
    return made


if __name__ == "__main__":
    dest = Path(sys.argv[1] if len(sys.argv) > 1 else "sample_images")
    for k in make(dest):
        print(dest / k)
