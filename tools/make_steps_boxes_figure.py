"""Every step of main G and close-up G drawn on the image: letter boxes, line boxes, lines, rotation profile."""
import sys, glob, yaml
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'tools'))
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
from skimage.filters import threshold_sauvola
from experiments._common import load_gray_float32
from modules import geometry_lines as GL, geometry_closeup as GC
from make_g_size_limits_figure import resize_text
FB = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 22)
FS = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 17)
cfg = yaml.safe_load(open(ROOT / 'configs/geometry_lines_frozen.yaml'))['lines']; P = {**GL.DEFAULTS, **cfg}
TW = 330

def tile(img, title, sub):
    img = img.copy(); img.thumbnail((TW, 300)); c = Image.new('RGB', (TW + 10, 370), 'white'); c.paste(img, (5, 62))
    d = ImageDraw.Draw(c); d.text((5, 4), title, font=FB, fill='black'); d.text((5, 34), sub, font=FS, fill=(70, 70, 70)); return c

def rgb(g): return Image.fromarray(g).convert('RGB')

def main_steps(a):
    res, info, pieces = GL.detect(a, P); s = info['scale']; H, W = a.shape
    g8 = cv2.resize(np.uint8(a * 255), (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA)
    pp = {**P}
    if info.get('window_px'):
        k = info['window_px'] / 31; pp.update(sauvola_window=info['window_px'], smear_px=max(1, int(round(9 * k))), letter_height_px=8 * k, line_tall_px=25 * k)
    ink = GL._text_mask(g8, pp)
    n, _, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    t1 = rgb(g8); d = ImageDraw.Draw(t1)
    for x, y, w, h, _ in st[1:]: d.rectangle([x, y, x + w, y + h], outline=(0, 170, 0), width=1)
    k = pp['smear_px']; sm = cv2.erode(cv2.dilate(ink, np.ones((1, 2 * k + 1), np.uint8)), np.ones((1, k), np.uint8))
    n2, _, st2, _ = cv2.connectedComponentsWithStats(sm, 8)
    t2 = rgb(255 - 255 * ink); d = ImageDraw.Draw(t2)
    for x, y, w, h, _ in st2[1:]: d.rectangle([x, y, x + w, y + h], outline=(0, 90, 255), width=2)
    t3 = rgb(g8); d = ImageDraw.Draw(t3)
    for q in pieces: d.line([(q[0], q[1]), (q[2], q[3])], fill=(255, 120, 0), width=3)
    if res is not None:
        vh, mg = res
        if abs(vh[2]) > 1e-9:
            V = vh[:2] / vh[2]
            for q in pieces: d.line([(q[0], q[1]), tuple(V)], fill=(255, 190, 120), width=1)
        a_, b_, c_ = mg; ys = np.array([0, g8.shape[0]]); xs = -(b_ * ys + c_) / a_
        d.line([(xs[0], 0), (xs[1], g8.shape[0])], fill=(0, 200, 0), width=3)
    o, u, fl = GL.apply(a, cfg)
    return [tile(t1, '① letter boxes', f'window {pp["sauvola_window"]}: each ink blob boxed ({n-1})'),
            tile(t2, '② line boxes', f'letters smeared {2*k+1} px sideways → {n2-1} row blobs'),
            tile(t3, '③ lines → meeting point', f'{len(pieces)} lines (orange) + margin (green)'),
            tile(rgb(np.uint8(o * 255)), '④ perspective warp', 'straightened' if not fl else 'G gives up → unchanged')]

def closeup_steps(a):
    H, W = a.shape; s1 = 1000 / max(H, W)
    g1 = cv2.resize(np.uint8(a * 255), (round(W * s1), round(H * s1)), interpolation=cv2.INTER_AREA)
    ink1 = (g1 < threshold_sauvola(g1, window_size=125, k=0.2)).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(ink1, 8)
    t1 = rgb(g1); d = ImageDraw.Draw(t1)
    hh = st[1:, 3]; ok = (hh >= 0.015 * g1.shape[0]) & (hh <= 0.25 * g1.shape[0]) & (st[1:, 2] <= 0.5 * g1.shape[1])
    for (x, y, w, h, _), k_ in zip(st[1:], ok): d.rectangle([x, y, x + w, y + h], outline=(0, 170, 0) if k_ else (220, 0, 0), width=2)
    m = GC.measure(a)
    if m is None: return None
    s, lh, ink = GC._work(a, m['letter_h1000'], GC.DEFAULTS)
    t2 = rgb(255 - 255 * ink)
    Hc, Wc = ink.shape
    R = cv2.getRotationMatrix2D((Wc / 2, Hc / 2), m['rotation'], 1.0); lev = cv2.warpAffine(ink, R, (Wc, Hc), flags=cv2.INTER_NEAREST)
    prof = lev.sum(1); bar = np.full((Hc, 120, 3), 255, np.uint8)
    for y, v in enumerate(prof): cv2.line(bar, (0, y), (int(119 * v / max(1, prof.max())), y), (40, 120, 255), 1)
    t3 = Image.fromarray(np.hstack([np.dstack([255 - 255 * lev] * 3).astype(np.uint8), bar]))
    kk = max(3, int(round(0.7 * lh))); stems = cv2.morphologyEx(lev, cv2.MORPH_OPEN, np.ones((kk, 1), np.uint8))
    n4, _, st4, _ = cv2.connectedComponentsWithStats(stems, 8)
    t4 = rgb(255 - 255 * lev); d = ImageDraw.Draw(t4)
    for x, y, w, h, _ in st4[1:]: d.rectangle([x, y, x + w, y + h], outline=(220, 0, 160), width=1)
    o, u, fl = GC.apply(a)
    return [tile(t1, '① letter boxes (125)', f'green kept → letter height {m["letter_h1000"]:.0f} px'),
            tile(t2, '② ink mask (no line boxes)', f'copy {Wc}×{Hc}, letters {lh:.0f} px, window {int(round(3*lh))|1}'),
            tile(t3, '③ rotation search', f'best {m["rotation"]:.1f}°: ink piles into rows (bars)'),
            tile(t4, '④ upright strokes', f'{n4-1} strokes (≥{kk} px) → slant {m["slant"]:.1f}°'),
            tile(rgb(np.uint8(o * 255)), '⑤ rotation + slant warp', 'straightened' if not fl else 'self-check failed → unchanged')]

base = load_gray_float32(Path(glob.glob(str(ROOT / 'data/photos/*/D10_a40_uniform_sharp.jpg'))[0]), 2000)
rows = [('MAIN G · 1× text', main_steps(base)), ('MAIN G · 6× text', main_steps(resize_text(base, 6))),
        ('CLOSE-UP G · 1× text', closeup_steps(base)), ('CLOSE-UP G · 6× text', closeup_steps(resize_text(base, 6)))]
Wt = 5 * (TW + 10) + 10; S = Image.new('RGB', (Wt, len(rows) * 410), 'white'); D = ImageDraw.Draw(S)
for i, (name, tiles) in enumerate(rows):
    D.text((8, i * 410 + 4), name, font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 26), fill=(150, 0, 0))
    for j, t in enumerate(tiles or []): S.paste(t, (j * (TW + 10), i * 410 + 38))
S.save(ROOT / 'guide/figures/g_steps_boxes.png'); print(S.size)
