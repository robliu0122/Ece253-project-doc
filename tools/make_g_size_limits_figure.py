"""Adaptive G size limits: shrink (page farther away) and zoom (camera closer) tilted dev photos."""
import sys, glob, yaml
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, cv2
from multiprocessing import Pool
from PIL import Image, ImageDraw, ImageFont
from experiments._common import load_gray_float32
from modules import geometry_lines as GL
cfg = yaml.safe_load(open(ROOT / 'configs/geometry_lines_frozen.yaml'))['lines']
FB = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 26)
FS = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 20)
SIZES = [0.1, 0.15, 0.2, 0.3, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0]
DEV = ['D01', 'D02', 'D05', 'D06', 'D09', 'D10']
FILES = [f for f in sorted(glob.glob(str(ROOT / 'data/photos/*/D*_a[24]0_uniform_sharp.jpg'))) if Path(f).stem[:3] in DEV]

def resize_text(a, z):
    h, w = a.shape
    if z < 1:   # page farther away: shrink onto a grey background of the same frame size
        c = np.full_like(a, 0.35); sm = cv2.resize(a, (int(w * z), int(h * z)), interpolation=cv2.INTER_AREA)
        y, x = (h - sm.shape[0]) // 2, (w - sm.shape[1]) // 2; c[y:y + sm.shape[0], x:x + sm.shape[1]] = sm; return c
    if z > 1:   # camera closer: crop 1/z of the frame (keeping the left margin) and enlarge
        ch, cw = int(h / z), int(w / z); y = int(np.clip(h * 0.62 - ch / 2, 0, h - ch)); x = int(w * 0.05)
        return cv2.resize(a[y:y + ch, x:x + cw], (w, h), interpolation=cv2.INTER_CUBIC)
    return a

def tilt_after(o):
    r, i, pc = GL.detect(o, cfg)
    return float(np.percentile([abs(np.degrees(np.arctan2(q[3] - q[1], q[2] - q[0]))) for q in pc], 90)) if len(pc) > 3 else np.nan

def job(arg):
    f, z = arg
    a = resize_text(load_gray_float32(Path(f), 2000), z)
    o, u, fl = GL.apply(a, cfg)
    return Path(f).stem, z, (not fl), (u.get('failure_reason') or ''), (np.nan if fl else tilt_after(o)), u.get('letter_height_measured')

if __name__ == '__main__':
    with Pool(8) as p: R = p.map(job, [(f, z) for z in SIZES for f in FILES])
    print('size   works   tilt after G   letter h measured   reasons')
    stats = {}
    for z in SIZES:
        rr = [r for r in R if r[1] == z]; ok = sum(r[2] for r in rr)
        reasons = {}
        for r in rr:
            if not r[2]: reasons[r[3]] = reasons.get(r[3], 0) + 1
        stats[z] = (ok, np.nanmedian([r[4] for r in rr]) if ok else np.nan)
        print(f'{z:>4}x  {ok:>2}/12   {stats[z][1]:5.1f}°        {np.median([r[5] or 0 for r in rr]):5.1f} px        {reasons}')
    # picture: one photo at every size, input above, G result below
    ex = [f for f in FILES if 'D01_a40' in f][0]
    cols = []
    for z in SIZES:
        a = resize_text(load_gray_float32(Path(ex), 2000), z)
        o, u, fl = GL.apply(a, cfg)
        ti = Image.fromarray((a * 255).astype(np.uint8)).convert('RGB'); ti.thumbnail((230, 270))
        to = Image.fromarray(((a if fl else o) * 255).astype(np.uint8)).convert('RGB'); to.thumbnail((230, 270))
        ok, tl = stats[z]
        col = Image.new('RGB', (240, 690), 'white'); d = ImageDraw.Draw(col)
        d.text((6, 4), f'{z:g}× text', font=FB, fill='black')
        col.paste(ti, (5, 44))
        d.text((6, 320), '→ G:', font=FS, fill=(60, 60, 60))
        col.paste(to, (5, 350))
        good = ok >= 10
        d.rectangle([0, 628, 239, 689], fill=(220, 245, 225) if good else ((255, 240, 200) if ok >= 4 else (255, 215, 215)))
        d.text((6, 634), f'works {ok}/12', font=FB, fill='black')
        d.text((6, 664), ('example: unchanged' if fl else 'example: straightened'), font=FS, fill=(60, 60, 60))
        cols.append(col)
    per = 6; nrow = (len(cols) + per - 1) // per
    S = Image.new('RGB', (250 * per, 700 * nrow + 70), 'white')
    D = ImageDraw.Draw(S)
    for i, c in enumerate(cols): S.paste(c, ((i % per) * 250, (i // per) * 700))
    D.text((6, 700 * nrow + 4), 'Top: the photo (dev D01, 40°), text made smaller (page farther away) or bigger (camera closer).  Bottom: what adaptive G returns.', font=FS, fill='black')
    D.text((6, 700 * nrow + 32), 'Box: how many of the 12 tilted dev photos G straightens at that size (green ≥10, yellow 4–9, red ≤3).', font=FS, fill='black')
    S.save(ROOT / 'guide/figures/g_size_limits.png'); print(S.size)
