"""How the adaptive G works: same page at full size and shrunk to 40%, fixed vs adaptive detection."""
import sys, glob, yaml
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
from experiments._common import load_gray_float32
from modules import geometry_lines as GL
FB = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 28)
FS = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 22)
cfg = yaml.safe_load(open(ROOT / 'configs/geometry_lines_frozen.yaml'))['lines']
FIX = {**cfg, 'letter_height_px': None, 'warp_region': 'frame'}  # the first, fixed G
def shrink(a, f):
    h, w = a.shape; c = np.full_like(a, 0.35); sm = cv2.resize(a, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
    y, x = (h - sm.shape[0]) // 2, (w - sm.shape[1]) // 2; c[y:y + sm.shape[0], x:x + sm.shape[1]] = sm; return c, (x, y, sm.shape[1], sm.shape[0])
DEV = ['D01', 'D02', 'D05', 'D06', 'D09', 'D10']
for f in sorted(glob.glob(str(ROOT / 'data/photos/*/D*_a[24]0_uniform_sharp.jpg'))):
    if Path(f).stem[:3] not in DEV: continue
    full = load_gray_float32(Path(f), 2000); small, box = shrink(full, 0.3)
    if GL.apply(small, FIX)[2] and not GL.apply(small, cfg)[2]:
        pid = Path(f).stem; break
print('example', pid)

def view(a, P, title):
    """What G 'sees': the line blobs at its working scale, with fitted lines, cropped to the text."""
    p = {**GL.DEFAULTS, **P}
    res, info, pieces = GL.detect(a, p)
    s = info['scale']; H, W = a.shape
    g8 = cv2.resize(np.uint8(np.rint(a * 255)), (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA if s <= 0.5 else cv2.INTER_CUBIC)
    ink = GL._text_mask(g8, p); k = p['smear_px']
    sm = cv2.erode(cv2.dilate(ink, np.ones((1, 2 * k + 1), np.uint8)), np.ones((1, k), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    hmed = float(np.median(st[1:, 3])) if n > 1 else 0
    rgb = np.dstack([255 - 150 * sm, 255 - 150 * sm, np.full_like(sm, 255, dtype=np.int32)]).astype(np.uint8)
    rgb[ink > 0] = (0, 0, 0)
    im = Image.fromarray(rgb); d = ImageDraw.Draw(im)
    for q in pieces: d.line([(q[0], q[1]), (q[2], q[3])], fill=(255, 120, 0), width=max(2, int(3 * s * 2)))
    # crop to the 16 pt paragraph region of the page
    if a is small:
        bx, by, bw, bh = box; fx0, fy0, fx1, fy1 = bx + 0.15 * bw, by + 0.58 * bh, bx + 0.6 * bw, by + 0.75 * bh
    else:
        fx0, fy0, fx1, fy1 = 0.15 * W, 0.58 * H, 0.6 * W, 0.75 * H
    im = im.crop([int(v * s) for v in (fx0, fy0, fx1, fy1)])
    o, u, fl = GL.apply(a, p); ok = not fl
    im = im.resize((640, int(im.height * 640 / im.width)), Image.NEAREST)
    subs = [f'working copy: letters {hmed:.0f} px tall', f'{len(pieces)} text lines found → ' + ('G works' if ok else 'G gives up: ' + str(u.get('failure_reason')).replace('_', ' '))]
    top = 50 + 30 * len(subs); c = Image.new('RGB', (650, im.height + top), 'white'); c.paste(im, (0, top))
    dd = ImageDraw.Draw(c); dd.text((6, 6), title, font=FB, fill='black')
    for i, t in enumerate(subs): dd.text((6, 44 + 30 * i), t, font=FS, fill=(40, 40, 40))
    return c, info, (o if ok else None)

def thumb(a, title):
    im = Image.fromarray((a * 255).astype(np.uint8)).convert('RGB'); im.thumbnail((400, 470))
    c = Image.new('RGB', (420, im.height + 50), 'white'); c.paste(im, (10, 46)); ImageDraw.Draw(c).text((6, 6), title, font=FB, fill='black'); return c

rows = []
for a, name in ((full, 'full size'), (small, 'page 30% size')):
    t0 = thumb(a, name)
    f1, i1, _ = view(a, FIX, 'fixed G')
    f2, i2, o2 = view(a, cfg, 'adaptive G')
    print(name, 'fixed', i1.get('n_pieces'), 'adaptive', i2.get('n_pieces'), 'measured h', i2.get('letter_height_measured'), 'scale', round(i2['scale'], 3))
    t3 = thumb(o2, 'adaptive G result') if o2 is not None else thumb(a, 'no result')
    H = max(t0.height, f1.height, f2.height, t3.height); r = Image.new('RGB', (t0.width + f1.width + f2.width + t3.width + 60, H), 'white')
    r.paste(t0, (0, 0)); r.paste(f1, (t0.width + 20, 0)); r.paste(f2, (t0.width + f1.width + 40, 0)); r.paste(t3, (t0.width + f1.width + f2.width + 60, 0)); rows.append(r)
W = max(r.width for r in rows); S = Image.new('RGB', (W, sum(r.height for r in rows) + 30), 'white'); y = 0
for r in rows: S.paste(r, (0, y)); y += r.height + 30
S.save(ROOT / 'guide/figures/g_adaptive.png'); print(S.size)
