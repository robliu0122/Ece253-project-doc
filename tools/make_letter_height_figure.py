"""How G measures letter height: ink blobs (connected components) kept vs rejected, and their heights."""
import sys, glob, yaml
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, cv2
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
from skimage.filters import threshold_sauvola
from experiments._common import load_gray_float32
FB = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 26)
FS = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 20)
pid = 'D01_a40_uniform_sharp'
a = load_gray_float32(Path(glob.glob(str(ROOT / f'data/photos/*/{pid}.jpg'))[0]), 2000)
s = 1000 / max(a.shape)
g8 = cv2.resize(np.uint8(np.rint(a * 255)), (round(a.shape[1] * s), round(a.shape[0] * s)), interpolation=cv2.INTER_AREA)
h, w = g8.shape
ink = (g8 < threshold_sauvola(g8, window_size=31, k=0.2)).astype(np.uint8)
n, lab, st, _ = cv2.connectedComponentsWithStats(ink, 8)
H, W, A = st[1:, 3], st[1:, 2], st[1:, 4]
keep = (H >= 3) & (H <= 0.04 * h) & (W <= 0.06 * w) & (A >= 4)
med = float(np.median(H[keep]))
print('blobs', n - 1, 'kept', keep.sum(), 'median height', med)
# picture: crop of the page, kept boxes green, rejected red
x0, y0, x1, y1 = int(0.05 * w), int(0.55 * h), int(0.55 * w), int(0.75 * h)
im = Image.fromarray(g8).convert('RGB').resize((w * 3, h * 3), Image.NEAREST)
d = ImageDraw.Draw(im)
for i in range(n - 1):
    bx, by, bw, bh = st[i + 1, :4]
    if bx + bw < x0 or bx > x1 or by + bh < y0 or by > y1: continue
    d.rectangle([bx * 3, by * 3, (bx + bw) * 3, (by + bh) * 3], outline=(0, 170, 0) if keep[i] else (230, 0, 0), width=2)
im = im.crop((x0 * 3, y0 * 3, x1 * 3, y1 * 3)); im = im.resize((1100, int(im.height * 1100 / im.width)), Image.NEAREST)
top = Image.new('RGB', (1100, im.height + 90), 'white'); top.paste(im, (0, 90)); dd = ImageDraw.Draw(top)
dd.text((6, 6), 'Each ink blob gets a box: green = counted, red = rejected', font=FB, fill='black')
dd.text((6, 46), f'{pid}, 1000 px working copy · {n-1} blobs on the page, {keep.sum()} kept · median height {med:.0f} px', font=FS, fill=(60, 60, 60))
# histogram
fig, ax = plt.subplots(figsize=(11, 3.2), dpi=100)
bins = np.arange(0, 45)
ax.hist(H[keep], bins=bins, color='#2a9d55', label='kept (letter-sized)')
ax.hist(H[~keep], bins=bins, color='#d62828', alpha=0.7, label='rejected (too big, too wide, or a speck)')
ax.axvline(med, color='k', ls='--'); ax.text(med + 0.5, ax.get_ylim()[1] * 0.85, f'median = {med:.0f} px', fontsize=12)
ax.set_xlabel('blob height (px)'); ax.set_ylabel('number of blobs'); ax.legend(frameon=False); ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout(); fig.savefig('/tmp/gcheck/_hist.png'); plt.close(fig)
hist = Image.open('/tmp/gcheck/_hist.png').convert('RGB')
S = Image.new('RGB', (1100, top.height + hist.height + 10), 'white'); S.paste(top, (0, 0)); S.paste(hist, (0, top.height + 10))
S.save(ROOT / 'guide/figures/g_letter_height.png'); print(S.size)
print('rejected reasons: too tall', ((H > 0.04 * h)).sum(), 'too wide', ((W > 0.06 * w)).sum(), 'too small', ((H < 3) | (A < 4)).sum())
