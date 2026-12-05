"""Zoomed view of the new G at pixel level (dev photo D01_a40_uniform_sharp)."""
import sys, glob, yaml
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
from experiments._common import load_gray_float32
from modules import geometry_lines as GL
FB = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 30)
FS = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 24)
cfg = yaml.safe_load(open(ROOT / 'configs/geometry_lines_frozen.yaml'))['lines']
pid = 'D01_a40_uniform_sharp'
img = load_gray_float32(Path(glob.glob(str(ROOT / f'data/photos/*/{pid}.jpg'))[0]), 2000)
H0, W0 = img.shape
def rgb(a): return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).convert('RGB')
def tile(im, title, subs, w=760):
    im = im.resize((w, int(im.height * w / im.width)), Image.NEAREST)
    top = 56 + 32 * len(subs); c = Image.new('RGB', (w, im.height + top), 'white'); c.paste(im, (0, top))
    d = ImageDraw.Draw(c); d.text((6, 8), title, font=FB, fill='black')
    for k, t in enumerate(subs): d.text((6, 50 + 32 * k), t, font=FS, fill=(60, 60, 60))
    return c

# region of the 16 pt paragraph in the input (fractions picked on this photo)
x0, y0, x1, y1 = int(0.17 * W0), int(0.60 * H0), int(0.55 * W0), int(0.72 * H0)
crop = img[y0:y1, x0:x1]

# detection masks at the 1000-px work scale, shown for the same region
s = cfg['work_long_edge'] / max(img.shape)
g8 = cv2.resize(np.uint8(np.rint(img * 255)), (round(W0 * s), round(H0 * s)), interpolation=cv2.INTER_AREA)
ink = GL._text_mask(g8, cfg)
k = cfg['smear_px']
sm = cv2.erode(cv2.dilate(ink, np.ones((1, 2 * k + 1), np.uint8)), np.ones((1, k), np.uint8))
X0, Y0, X1, Y1 = [int(v * s) for v in (x0, y0, x1, y1)]
inkc = 1 - ink[Y0:Y1, X0:X1].astype(np.float32)
smc = np.dstack([1 - 0.6 * sm[Y0:Y1, X0:X1]] * 3).astype(np.float32)
smc[..., 2] = np.where(sm[Y0:Y1, X0:X1] > 0, 1.0, smc[..., 2])
smc_im = Image.fromarray((smc * 255).astype(np.uint8))
pieces = GL._line_pieces(ink, cfg)
d = ImageDraw.Draw(smc_im)
for q in pieces:
    a = [(q[0] - X0, q[1] - Y0), (q[2] - X0, q[3] - Y0)]
    d.line(a, fill=(255, 120, 0), width=3)

# after G: map the crop corners through the homography to find the same text
out, u, _ = GL.apply(img, cfg)
Hm = np.array(u['homography'])
pts = np.array([[x0, y0, 1], [x1, y0, 1], [x1, y1, 1], [x0, y1, 1]], float).T
q = Hm @ pts; q = q[:2] / q[2]
ox0, oy0 = np.floor(q.min(1)).astype(int); ox1, oy1 = np.ceil(q.max(1)).astype(int)
outc = out[max(oy0, 0):oy1, max(ox0, 0):ox1]
# without the width fix, same idea
out_nw, u_nw, _ = GL.apply(img, {**cfg, 'target_letter_aspect': None})
Hn = np.array(u_nw['homography']); qn = Hn @ pts; qn = qn[:2] / qn[2]
nx0, ny0 = np.floor(qn.min(1)).astype(int); nx1, ny1 = np.ceil(qn.max(1)).astype(int)
nwc = out_nw[max(ny0, 0):ny1, max(nx0, 0):nx1]

t1 = tile(rgb(crop), 'A · input pixels (40° tilt)', [f'16 pt paragraph, {crop.shape[1]}×{crop.shape[0]} px of the 2000 px photo'])
t2 = tile(rgb(inkc), 'B · ink mask (Sauvola, per pixel)', ['pixel is ink if darker than mean − k·std', 'of its 31×31 neighbourhood (1000 px copy)'])
t3 = tile(smc_im, 'C · letters smeared sideways → line blobs', ['dilate 19 px wide, erode 9 px: words merge', 'orange = line fitted; blobs where 2 rows touched are dropped'])
t4 = tile(rgb(nwc), 'D · after the warp (lines parallel)', ['each output pixel pulls its value from the', 'input through the inverse homography (bilinear)'])
t5 = tile(rgb(outc), 'E · after the width fix', [f'whole page stretched ×{u["width_stretch"]:.2f} sideways', 'letters back to flat shape (0.83 wide/tall)'])
tiles = [t1, t2, t3, t4, t5]
W = 2 * 760 + 30; rows = [tiles[0:2], tiles[2:4], tiles[4:5]]
Hh = sum(max(t.height for t in r) for r in rows) + 30 * len(rows)
S = Image.new('RGB', (W, Hh), 'white'); y = 0
for r in rows:
    x = 0
    for t in r: S.paste(t, (x, y)); x += 790
    y += max(t.height for t in r) + 30
S.save(ROOT / 'guide/figures/g_zoom_pixels.png'); print(S.size, 'stretch', u['width_stretch'])
