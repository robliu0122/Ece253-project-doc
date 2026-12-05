"""Explainer figures: how the new G works and how B v2 works (dev photo D01, OCR scores)."""
import sys, glob, yaml
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
from experiments._common import load_gray_float32, load_ground_truth
from experiments.run_test import ocr_scores
from modules import geometry_lines as GL, deblur, deblur_v2

FB = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 30)
FS = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 24)
gcfg = yaml.safe_load(open(ROOT / 'configs/geometry_lines_frozen.yaml'))['lines']
w = yaml.safe_load(open(ROOT / 'configs/deblur_frozen.yaml'))['wiener']
BP = {k: w[k] for k in ('method', 'psf', 'sigma', 'regularization', 'boundary', 'pad_width', 'taper_width')}

def load(pid):
    return load_gray_float32(Path(glob.glob(str(ROOT / f'data/photos/*/{pid}.jpg'))[0]), 2000), load_ground_truth(pid[:3])

def rgb(a): return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).convert('RGB')

def panel(im, title, sub, h=760):
    im = im.copy(); im.thumbnail((10_000, h))
    subs = sub.split(' | ')
    tw = max([FB.getlength(title)] + [FS.getlength(t) for t in subs]) + 20
    W = int(max(im.width, tw)); top = 56 + 32 * len(subs)
    c = Image.new('RGB', (W, h + top + 10), 'white'); c.paste(im, ((W - im.width) // 2, top))
    d = ImageDraw.Draw(c); d.text((10, 8), title, font=FB, fill='black')
    for k, t in enumerate(subs): d.text((10, 50 + 32 * k), t, font=FS, fill=(60, 60, 60))
    return c

def row(panels, out, gap=24):
    W = sum(p.width for p in panels) + gap * (len(panels) - 1); H = max(p.height for p in panels)
    s = Image.new('RGB', (W, H), 'white'); x = 0
    for i, p in enumerate(panels):
        s.paste(p, (x, 0)); x += p.width + gap
        if i < len(panels) - 1:
            d = ImageDraw.Draw(s); d.text((x - gap + 2, H // 2), '→', font=FB, fill=(200, 0, 0))
    s.save(out); return s

def zoom(a, box):  # box in fractions
    h, w = a.shape; x0, y0, x1, y1 = box
    return rgb(a[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)])

# ---------- G ----------
pid = 'D01_a40_uniform_sharp'
img, ref = load(pid)
s0 = ocr_scores(img, ref)
res, info, pieces = GL.detect(img, gcfg)
vh, margin = res
sc = info['scale']
vis = rgb(img); d = ImageDraw.Draw(vis)
V = vh[:2] / vh[2] / sc if abs(vh[2]) > 1e-9 else None
for q in pieces:
    x0, y0, x1, y1 = [v / sc for v in q[:4]]
    if V is not None:  # extend each text line toward the vanishing point (thin), piece itself thick
        d.line([(x0, y0), tuple(V)], fill=(255, 170, 0), width=2)
    d.line([(x0, y0), (x1, y1)], fill=(0, 160, 255), width=9)
# margin line
a_, b_, c_ = margin; H = img.shape[0]
ys = np.array([0, H * sc]); xs = -(b_ * ys + c_) / a_
d.line([(xs[0] / sc, 0), (xs[1] / sc, H)], fill=(0, 200, 0), width=8)
p1 = panel(vis, '1 · find text lines', f'{len(pieces)} text lines (blue) | all point to one spot (orange) | left margin (green)')
out_nw, u_nw, _ = GL.apply(img, {**gcfg, 'target_letter_aspect': None})
s1 = ocr_scores(out_nw, ref)
out_w, u_w, _ = GL.apply(img, gcfg)
s2 = ocr_scores(out_w, ref)
p0 = panel(rgb(img), '0 · tilted photo (40°)', f'16 pt error {100*s0["cer_pt16"]:.1f}% · page {100*s0["cer"]:.1f}%')
p2 = panel(rgb(out_nw), '2 · make lines parallel', f'16 pt {100*s1["cer_pt16"]:.1f}% · page {100*s1["cer"]:.1f}% | letters still too narrow')
p3 = panel(rgb(out_w), '3 · width fix', f'stretch until letters look flat | 16 pt {100*s2["cer_pt16"]:.1f}% · page {100*s2["cer"]:.1f}%')
row([p0, p1, p2, p3], ROOT / 'guide/figures/g_how_it_works.png')
print('G', pid, [round(100 * s['cer_pt16'], 1) for s in (s0, s1, s2)], [round(100 * s['cer'], 1) for s in (s0, s1, s2)], 'stretch', round(u_w['width_stretch'], 2))

# ---------- B v2 ----------
GP = gcfg
def through_g(a):
    o, u, f = GL.apply(a, GP); return a if (f or u.get('skipped')) else o
P2 = {'gamma': 1, 'r_ref': 5.3}
BIG = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 44)
rows_img = []
for pid, tag in (('D02_a40_uniform_blur', 'a win'), ('D09_a40_uniform_blur', 'a loss')):
    img, ref = load(pid)
    r = deblur_v2.strip_widths(img, deblur_v2.DEFAULTS)
    b1, _, _ = deblur.apply(img, BP)
    b2, u2, _ = deblur_v2.apply(img, P2)
    sr = ocr_scores(through_g(img), ref); sb1 = ocr_scores(through_g(b1), ref); sb2 = ocr_scores(through_g(b2), ref)
    vis = rgb(img); d = ImageDraw.Draw(vis); Wd, Hd = vis.size
    for i, (ri, sg) in enumerate(zip(r, u2['strip_sigma'])):
        x0 = int(i * Wd / 3)
        if i: d.line([(x0, 0), (x0, Hd)], fill=(255, 0, 0), width=6)
        d.rectangle([x0 + 10, Hd - 190, x0 + Wd // 3 - 10, Hd - 20], fill=(255, 255, 255), outline=(255, 0, 0), width=4)
        d.text((x0 + 24, Hd - 175), f'blur {ri:.1f}', font=BIG, fill='black')
        d.text((x0 + 24, Hd - 110), f'σ = {sg:.1f}', font=BIG, fill=(200, 0, 0))
    box = (0.05, 0.40, 0.60, 0.60)
    q0 = panel(vis, f'{pid} ({tag})', f'1 · blur measured per strip → σ per strip | no deblur, G only: 16 pt {100*sr["cer_pt16"]:.1f}%', h=520)
    q1 = panel(zoom(b1, box), '2a · frozen B: one σ = 3.5', f'+ G: 16 pt {100*sb1["cer_pt16"]:.1f}% · page {100*sb1["cer"]:.1f}%', h=300)
    q2 = panel(zoom(b2, box), '2b · B v2: σ per strip', f'+ G: 16 pt {100*sb2["cer_pt16"]:.1f}% · page {100*sb2["cer"]:.1f}%', h=300)
    rows_img.append(row([q0, q1, q2], ROOT / f'results/logs/gcheck/_bv2_{pid}.png'))
    print('Bv2', pid, 'widths', np.round(r, 2), 'sigmas', np.round(u2['strip_sigma'], 2), [round(100 * x['cer_pt16'], 1) for x in (sr, sb1, sb2)], [round(100 * x['cer'], 1) for x in (sr, sb1, sb2)])
W = max(t.width for t in rows_img); S = Image.new('RGB', (W, sum(t.height for t in rows_img) + 30), 'white'); y = 0
for t in rows_img: S.paste(t, (0, y)); y += t.height + 30
S.save(ROOT / 'guide/figures/bv2_how_it_works.png')
