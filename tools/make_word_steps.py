"""Follow one word ('made', page D10, 40 deg) through every step of the main G, pixel level."""
import sys, glob, yaml, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, cv2, pytesseract
from PIL import Image, ImageDraw, ImageFont
from skimage.filters import threshold_sauvola
from experiments._common import load_gray_float32
from harness import run_ocr as RO
from modules import geometry_lines as GL
OUT = ROOT / 'guide/figures/word_made'
FB = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 26)
FS = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 20)
cfg = yaml.safe_load(open(ROOT / 'configs/geometry_lines_frozen.yaml'))['lines']; P = {**GL.DEFAULTS, **cfg}
a = load_gray_float32(Path(glob.glob(str(ROOT / 'data/photos/*/D10_a40_uniform_sharp.jpg'))[0]), 2000)
out, used, fl = GL.apply(a, cfg); Hf = np.array(used['homography'])
# find 'made' (after 'Hillary') in the straightened output
RO._configure_tesseract_cmd()
d = pytesseract.image_to_data(np.uint8(out * 255), config='--oem 1 --psm 6 --dpi 300', output_type=pytesseract.Output.DICT)
idx = [i for i, t in enumerate(d['text']) if t.strip().lower() == 'made']
i = idx[0]; bx = (d['left'][i], d['top'][i], d['width'][i], d['height'][i])
print('found made in output at', bx, 'occurrences', len(idx))
ox, oy, ow, oh = bx
corn_out = np.array([[ox, oy, 1], [ox + ow, oy, 1], [ox + ow, oy + oh, 1], [ox, oy + oh, 1]], float).T
ci = np.linalg.inv(Hf) @ corn_out; ci = (ci[:2] / ci[2]).T          # word corners in the input photo (2000 px)
# working copy (what G sees)
s = used['scale']; H, W = a.shape
g8 = cv2.resize(np.uint8(np.rint(a * 255)), (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA)
cw = ci * s                                                         # word corners on the working copy
x0, y0 = np.floor(cw.min(0)).astype(int) - 14; x1, y1 = np.ceil(cw.max(0)).astype(int) + 14
x0, y0 = max(0, x0), max(0, y0)
Z = 14                                                              # zoom: each working pixel = 14x14 screen px
def zoom(img, grid=True):
    im = Image.fromarray(img).convert('RGB').resize((img.shape[1] * Z, img.shape[0] * Z), Image.NEAREST)
    if grid:
        dr = ImageDraw.Draw(im)
        for x in range(0, im.width, Z): dr.line([(x, 0), (x, im.height)], fill=(225, 225, 225), width=1)
        for y in range(0, im.height, Z): dr.line([(0, y), (im.width, y)], fill=(225, 225, 225), width=1)
    return im
def save(im, name, title):
    c = Image.new('RGB', (im.width + 20, im.height + 60), 'white'); c.paste(im, (10, 50))
    ImageDraw.Draw(c).text((10, 10), title, font=FB, fill='black'); c.save(OUT / name); print('saved', name, c.size)
crop = g8[y0:y1, x0:x1]
info = {'working_copy_scale': s, 'crop_on_working_copy': [int(x0), int(y0), int(x1), int(y1)]}
# 1 · input pixels
im = zoom(crop)   # only G's own drawings below: no word box (G never looks at single words)
save(im, '1_input.png', '1 · input pixels')
# 2 · ink test for two pixels
win = int(P['sauvola_window']) | 1
T = threshold_sauvola(g8, window_size=win, k=P['sauvola_k'])
ink = (g8 < T).astype(np.uint8)
im = zoom(np.where(ink[y0:y1, x0:x1] > 0, 30, 245).astype(np.uint8)); dr = ImageDraw.Draw(im)
inkpix = np.argwhere(ink[y0:y1, x0:x1] > 0); paper = np.argwhere(ink[y0:y1, x0:x1] == 0)
pi = inkpix[len(inkpix) // 2]; pp = paper[len(paper) // 3]
expl = []
for (yy, xx), col in ((pi, (255, 0, 0)), (pp, (0, 120, 255))):
    Y, X = yy + y0, xx + x0
    nb = g8[max(0, Y - win // 2):Y + win // 2 + 1, max(0, X - win // 2):X + win // 2 + 1].astype(float)
    mu, sd = nb.mean(), nb.std()
    expl.append(dict(pixel=[int(X), int(Y)], value=int(g8[Y, X]), mean=round(mu, 1), std=round(sd, 1), threshold=round(float(T[Y, X]), 1), ink=bool(ink[Y, X])))
    dr.rectangle([xx * Z, yy * Z, (xx + 1) * Z, (yy + 1) * Z], outline=col, width=4)
    dr.rectangle([(xx - win // 2) * Z, (yy - win // 2) * Z, (xx + win // 2 + 1) * Z, (yy + win // 2 + 1) * Z], outline=col, width=2)
info['ink_test'] = expl
save(im, '2_ink.png', f'2 · ink test ({win}×{win})')
# 3 · letter blobs
mask = GL._text_mask(g8, P)
n, lab, st, _ = cv2.connectedComponentsWithStats(mask, 8)
im = zoom(np.where(mask[y0:y1, x0:x1] > 0, 30, 245).astype(np.uint8)); dr = ImageDraw.Draw(im)
blobs = []
for k in range(1, n):
    bx_, by_, bw_, bh_, ar = st[k]
    if bx_ + bw_ < x0 or bx_ > x1 or by_ + bh_ < y0 or by_ > y1: continue
    dr.rectangle([(bx_ - x0) * Z, (by_ - y0) * Z, (bx_ - x0 + bw_) * Z, (by_ - y0 + bh_) * Z], outline=(0, 170, 0), width=3)
    dr.text(((bx_ - x0) * Z + 2, (by_ - y0 + bh_) * Z + 2), f'{bh_}px', font=FS, fill=(0, 120, 0)); blobs.append([int(bx_), int(by_), int(bw_), int(bh_)])
info['letter_blobs'] = blobs
save(im, '3_letters.png', '3 · letter blobs')
# 4 · smear into a row blob + fitted line
k = P['smear_px']
sm = cv2.erode(cv2.dilate(mask, np.ones((1, 2 * k + 1), np.uint8)), np.ones((1, k), np.uint8))
pieces = GL._line_pieces(mask, P)
im = zoom(np.where(sm[y0:y1, x0:x1] > 0, 170, 245).astype(np.uint8)); dr = ImageDraw.Draw(im)
mm = mask[y0:y1, x0:x1] > 0
arr = np.array(im); 
for yy, xx in np.argwhere(mm): arr[yy * Z:(yy + 1) * Z, xx * Z:(xx + 1) * Z] = (30, 30, 30)
im = Image.fromarray(arr); dr = ImageDraw.Draw(im)
cx, cy = cw[:, 0].mean(), cw[:, 1].mean()
def y_at(q, x): return q[1] + (q[3] - q[1]) * (x - q[0]) / max(1e-6, q[2] - q[0])
best = min(pieces, key=lambda q: abs(y_at(q, cx) - cy) if q[0] - 5 <= cx <= q[2] + 5 else 1e9)
ang = np.degrees(np.arctan2(best[3] - best[1], best[2] - best[0]))
n2, lab2, st2, _ = cv2.connectedComponentsWithStats(sm, 8)
wid = lab2[int(round(cy)), int(round(cx))] if sm[int(round(cy)), int(round(cx))] else 0
row = None
if wid:
    rx, ry, rw, rh, _ = st2[wid]; rej = rh > 0.25 * rw + P.get('line_tall_px', 25)
    row = dict(box=[int(rx), int(ry), int(rw), int(rh)], limit=round(0.25 * rw + 25, 1), rejected=bool(rej))
# colour each row blob by G's own decision: grey = kept row, light red = rejected (too tall for its width)
arr = np.array(im)
for j in np.unique(lab2[y0:y1, x0:x1]):
    if j == 0: continue
    _, _, rw_, rh_, _ = st2[j]
    if rh_ > 0.25 * rw_ + P.get('line_tall_px', 25):
        sel = (lab2[y0:y1, x0:x1] == j) & ~mm
        for yy, xx in np.argwhere(sel): arr[yy * Z + 1:(yy + 1) * Z, xx * Z + 1:(xx + 1) * Z] = (245, 160, 160)
im = Image.fromarray(arr); dr = ImageDraw.Draw(im)
dr.line([((best[0] - x0) * Z, (y_at(best, best[0]) - y0) * Z), ((best[2] - x0) * Z, (y_at(best, best[2]) - y0) * Z)], fill=(255, 120, 0), width=5)
info['row_of_made'] = row
info['nearest_used_line'] = dict(angle_deg=round(ang, 2), y_at_word=round(y_at(best, cx), 1), word_y=round(cy, 1), smear_px=2 * k + 1, trim_px=k)
save(im, '4_row.png', '4 · row blobs (grey kept, red rejected)')
# 5 · this line among all lines → meeting point (medium view)
vh = np.array(used['vp_text']); V = vh[:2] / vh[2] if abs(vh[2]) > 1e-9 else None
X0, Y0, X1, Y1 = max(0, x0 - 120), max(0, y0 - 80), min(g8.shape[1], x1 + 200), min(g8.shape[0], y1 + 80)
m5 = Image.fromarray(g8[Y0:Y1, X0:X1]).convert('RGB'); m5 = m5.resize((m5.width * 3, m5.height * 3), Image.NEAREST); dr = ImageDraw.Draw(m5)
for q in pieces:
    if q[1] < Y0 - 40 or q[1] > Y1 + 40: continue
    col = (255, 120, 0) if q is best else (255, 190, 140)
    dr.line([((q[0] - X0) * 3, (q[1] - Y0) * 3), ((q[2] - X0) * 3, (q[3] - Y0) * 3)], fill=col, width=4 if q is best else 2)
    if V is not None: dr.line([((q[0] - X0) * 3, (q[1] - Y0) * 3), ((V[0] - X0) * 3, (V[1] - Y0) * 3)], fill=(255, 210, 170), width=1)
info['meeting_point_working_copy'] = None if V is None else [round(float(V[0]), 1), round(float(V[1]), 1)]
save(m5, '5_lines_meet.png', '5 · lines point to one spot')
# 6 · after the warp
q = (np.array([ox, oy, ow, oh]))
pad = 30
oc = np.uint8(out[max(0, oy - pad):oy + oh + pad, max(0, ox - 3 * pad):ox + ow + 3 * pad] * 255)
im = Image.fromarray(oc).convert('RGB'); im = im.resize((im.width * 4, im.height * 4), Image.NEAREST); dr = ImageDraw.Draw(im)
info['after_warp_box_2000px'] = [int(v) for v in bx]; info['width_stretch'] = used.get('width_stretch')
save(im, '6_after_warp.png', '6 · after the warp')
json.dump(info, open(OUT / 'numbers.json', 'w'), indent=1, default=float); print(json.dumps(info, default=float)[:1500])
