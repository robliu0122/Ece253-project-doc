"""Letter sizes at 1x, 6x, 8x: the 2000 px photo G receives, with letters boxed and heights labelled."""
import sys, glob
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'tools'))
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
from skimage.filters import threshold_sauvola
from experiments._common import load_gray_float32
from make_g_size_limits_figure import resize_text
FB = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 34)
FS = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 26)
base = load_gray_float32(Path(glob.glob(str(ROOT / 'data/photos/*/D01_a40_uniform_sharp.jpg'))[0]), 2000)
cols = []
for z in (1, 6, 8):
    a = resize_text(base, z) if z > 1 else base
    # measure letters on a copy shrunk by z (so letters are ~normal size for the 31x31 window), then scale back
    d = 2 * z   # 1x is measured on G's usual 1000 px copy; bigger text on proportionally smaller copies
    sm = cv2.resize(np.uint8(a * 255), (a.shape[1] // d, a.shape[0] // d), interpolation=cv2.INTER_AREA)
    ink = (sm < threshold_sauvola(sm, window_size=31, k=0.2)).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    H, W, A = st[1:, 3], st[1:, 2], st[1:, 4]
    keep = (H >= 3) & (H <= 40) & (W <= 60) & (A >= 4) & (st[1:, 0] > 0.15 * sm.shape[1])
    med = float(np.median(H[keep])) * d if keep.any() else 0
    im = Image.fromarray((a * 255).astype(np.uint8)).convert('RGB'); dr = ImageDraw.Draw(im)
    idx = np.where(keep)[0]
    rng = np.random.default_rng(1); pick = rng.choice(idx, min(len(idx), 6 if z > 1 else 10), replace=False) if len(idx) else []
    for i in pick:
        x, y, w, h = (st[i + 1, :4] * d)
        dr.rectangle([x, y, x + w, y + h], outline=(255, 0, 0), width=max(3, z))
        dr.text((x, max(0, y - 36)), f'{h}px', font=FS, fill=(255, 0, 0))
    im.thumbnail((560, 680))
    c = Image.new('RGB', (580, im.height + 120), 'white'); c.paste(im, (10, 110)); D = ImageDraw.Draw(c)
    D.text((10, 6), f'{z}× text', font=FB, fill='black')
    D.text((10, 50), f'letter height ≈ {med:.0f} px of 2000', font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 26), fill=(40, 40, 40))
    D.text((10, 80), f'≈ {100*med/2000:.1f}% of the photo height', font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 22), fill=(90, 90, 90))
    cols.append(c); print(z, 'median letter height (2000 px image):', med, 'blobs kept', int(keep.sum()))
S = Image.new('RGB', (sum(c.width for c in cols) + 20, max(c.height for c in cols)), 'white'); x = 0
for c in cols: S.paste(c, (x, 0)); x += c.width + 10
S.save(ROOT / 'guide/figures/g_big_letters.png'); print(S.size)
