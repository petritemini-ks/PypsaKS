"""Small copies of every figure that open in any viewer.

The journal files are saved at 600 dpi and reach 12,000 pixels a side. Some
image viewers, especially over a remote desktop, cannot draw them. The
originals are never changed.
"""
from pathlib import Path

LONGEST_SIDE = 3000


def write(out):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    out = Path(out); target = out/'figure_previews'; target.mkdir(exist_ok=True); made = []
    for source in sorted([*out.joinpath('main_figures').rglob('*.png'), *out.joinpath('supplementary').rglob('*.png')]):
        with Image.open(source) as image:
            image = image.convert('RGB'); image.thumbnail((LONGEST_SIDE, LONGEST_SIDE), Image.LANCZOS)
            image.save(target/source.name)
        made.append(source.name)
    print(f'[PREVIEWS] {len(made)} small copies saved in {target}', flush=True)
    return made
