"""Close-up G (the 6x/8x path) step by step, G's view only: one picture per step, pixel level.
Same page as the 'made' set (D10, 40 deg), text enlarged 6x and 8x. Writes guide/figures/closeup_steps/<z>x/."""
import sys, glob, yaml, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'tools'))
import numpy as np, cv2
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
from skimage.filters import threshold_sauvola
from experiments._common import load_gray_float32
from modules import geometry_lines as GL, geometry_closeup as GC
from make_g_size_limits_figure import resize_text
FB = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 26)
FS = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 18)
cfg = yaml.safe_load(open(ROOT / 'configs/geometry_lines_frozen.yaml'))['lines']
P = dict(GC.DEFAULTS)
GRID = (215, 215, 215)


def zoom(img, Z, grid=True):
    im = Image.fromarray(img).convert('RGB').resize((img.shape[1] * Z, img.shape[0] * Z), Image.NEAREST)
    if grid and Z >= 5:
        dr = ImageDraw.Draw(im)
        for x in range(0, im.width, Z): dr.line([(x, 0), (x, im.height)], fill=GRID, width=1)
        for y in range(0, im.height, Z): dr.line([(0, y), (im.width, y)], fill=GRID, width=1)
    return im


def fit(im, maxw=1400, maxh=1300):
    r = min(1.0, maxw / im.width, maxh / im.height)
    return im if r == 1 else im.resize((round(im.width * r), round(im.height * r)), Image.NEAREST)


def save(im, out, name, title):
    im = fit(im)
    tw = int(ImageDraw.Draw(im).textlength(title, font=FB))
    c = Image.new('RGB', (max(im.width, tw) + 20, im.height + 60), 'white'); c.paste(im, (10, 50))
    ImageDraw.Draw(c).text((10, 10), title, font=FB, fill='black'); c.save(out / name)


def plot_curve(xs, ys, best, xlabel, path_png):
    fig, ax = plt.subplots(figsize=(7, 2.6), dpi=110)
    ax.plot(xs, np.array(ys) / max(ys), color='#2b6cb0'); ax.axvline(best, color='#d33', lw=1.5)
    ax.set_xlabel(xlabel); ax.set_ylabel('peakiness (rel.)'); ax.set_title(f'best = {best:.1f}°', fontsize=11)
    fig.tight_layout(); fig.savefig(path_png); plt.close(fig)
    return Image.open(path_png).convert('RGB')


def score_fn(mask, axis, shear):
    """Exactly GC._profile_angle's score, returned so we can draw it."""
    h, w = mask.shape; pad = int(0.5 * max(h, w))
    m = cv2.copyMakeBorder(mask.astype(np.float32), pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    H, W = m.shape; c = (W / 2, H / 2)

    def warp(a):
        if shear:
            M = np.float32([[1, np.tan(np.radians(a)), -np.tan(np.radians(a)) * c[1]], [0, 1, 0]])
        else:
            M = cv2.getRotationMatrix2D(c, a, 1.0)
        return cv2.warpAffine(m, M, (W, H), flags=cv2.INTER_NEAREST)

    def score(a):
        return float((warp(a).sum(axis=axis) ** 2).sum())
    return score, warp, pad


def with_row_profile(m01, color=(40, 120, 255), width=160):
    """Ink mask (black on white) plus a bar per row = ink count in that row."""
    Hc, Wc = m01.shape; prof = m01.sum(1)
    bar = np.full((Hc, width, 3), 255, np.uint8)
    for y, v in enumerate(prof):
        if v: cv2.line(bar, (0, y), (int((width - 1) * v / max(1, prof.max())), y), color, 1)
    img = np.dstack([255 - 255 * m01.astype(np.uint8)] * 3)
    return np.hstack([img, np.full((Hc, 6, 3), 200, np.uint8), bar])


def with_col_profile(base_rgb, m01, color=(200, 0, 150), height=120):
    Hc, Wc = m01.shape; prof = m01.sum(0)
    bar = np.full((height, Wc, 3), 255, np.uint8)
    for x, v in enumerate(prof):
        if v: cv2.line(bar, (x, height - 1), (x, height - 1 - int((height - 1) * v / max(1, prof.max()))), color, 1)
    return np.vstack([base_rgb, np.full((6, Wc, 3), 200, np.uint8), bar])


def run(z):
    out = ROOT / f'guide/figures/closeup_steps/{z}x'; out.mkdir(parents=True, exist_ok=True)
    base = load_gray_float32(Path(glob.glob(str(ROOT / 'data/photos/*/D10_a40_uniform_sharp.jpg'))[0]), 2000)
    a = resize_text(base, z)
    full_out, full_used, full_fail = GL.apply(a, cfg)          # the real pipeline call
    info = {'zoom': z, 'pipeline_failed': bool(full_fail),
            'pipeline_path': 'closeup' if 'closeup' in json.dumps(full_used, default=str)[:100000] else 'main'}
    H, W = a.shape

    # 1 · the 1000 px copy G works on
    s1 = 1000 / max(H, W)
    g1 = cv2.resize(np.uint8(np.rint(a * 255)), (round(W * s1), round(H * s1)), interpolation=cv2.INTER_AREA)
    save(Image.fromarray(g1).convert('RGB'), out, '1_input.png', f'1 · input (1000 px copy, {g1.shape[1]}×{g1.shape[0]})')

    # 2 · ink test with the big 125 window (for measuring letter height)
    T1 = threshold_sauvola(g1, window_size=125, k=0.2); ink1 = (g1 < T1).astype(np.uint8)
    im = Image.fromarray(np.where(ink1 > 0, 30, 245).astype(np.uint8)).convert('RGB'); dr = ImageDraw.Draw(im)
    # example pixels: the ink pixel of a letter-sized blob nearest the centre, and the nearest paper pixel above it
    nL, labL, stL, _ = cv2.connectedComponentsWithStats(ink1, 8)
    okL = np.zeros(nL, bool); hL = stL[:, 3]; okL[(hL >= 0.015 * g1.shape[0]) & (hL <= 0.25 * g1.shape[0])] = True; okL[0] = False
    cand = np.argwhere(okL[labL]); ctr = np.array(g1.shape) / 2
    yy, xx = cand[np.argmin(((cand - ctr) ** 2).sum(1))]
    pap = np.argwhere((ink1 == 0) & (g1 > np.median(g1)))
    py, px = pap[np.argmin(((pap - (yy - 40, xx)) ** 2).sum(1))]
    tests = []
    for (Y, X), col in (((yy, xx), (255, 0, 0)), ((py, px), (0, 120, 255))):
        nb = g1[max(0, Y - 62):Y + 63, max(0, X - 62):X + 63].astype(float)
        tests.append(dict(pixel=[int(X), int(Y)], value=int(g1[Y, X]), mean=round(nb.mean(), 1), std=round(nb.std(), 1),
                          threshold=round(float(T1[Y, X]), 1), ink=bool(ink1[Y, X])))
        dr.rectangle([X - 4, Y - 4, X + 4, Y + 4], outline=col, width=3)
        dr.rectangle([X - 62, Y - 62, X + 62, Y + 62], outline=col, width=3)
    info['ink_test_125'] = tests
    save(im, out, '2_ink_125.png', '2 · ink test (125×125)')

    # 3 · blobs: keep letter-sized ones, median height
    n, _, st, _ = cv2.connectedComponentsWithStats(ink1, 8)
    hh, ww = st[1:, 3], st[1:, 2]; Hg, Wg = g1.shape
    ok = (hh >= 0.015 * Hg) & (hh <= 0.25 * Hg) & (ww <= 0.5 * Wg)
    h1000 = float(np.median(hh[ok]))
    im = Image.fromarray(np.where(ink1 > 0, 30, 245).astype(np.uint8)).convert('RGB'); dr = ImageDraw.Draw(im)
    for (x, y, w, h, _), k_ in zip(st[1:], ok):
        if not k_ and h < 0.015 * Hg: continue          # specks: too small to draw
        dr.rectangle([x, y, x + w, y + h], outline=(0, 170, 0) if k_ else (220, 0, 0), width=3 if k_ else 4)
        if k_: dr.text((x + 2, y + h + 2), f'{h}', font=FS, fill=(0, 120, 0))
    info['blobs'] = dict(kept=int(ok.sum()), dropped_big=int(((hh > 0.25 * Hg) | (ww > 0.5 * Wg)).sum()),
                         min_h=round(0.015 * Hg, 1), max_h=round(0.25 * Hg, 1), median_h=h1000)
    save(im, out, '3_letter_height.png', f'3 · letter blobs → median height {h1000:.0f} px')

    # 4 · working copy with letters ~24 px, ink mask with a 3-letter window, odd blobs dropped
    s = min(P['max_copy_edge'] / max(H, W), P['letter_px'] / (h1000 / s1))
    g8 = cv2.resize(np.uint8(np.rint(a * 255)), (max(8, round(W * s)), max(8, round(H * s))), interpolation=cv2.INTER_AREA)
    lh = h1000 / s1 * s; win = int(round(P['window_letters'] * lh)) | 1
    rawink = (g8 < threshold_sauvola(g8, window_size=max(15, win), k=0.2)).astype(np.uint8)
    s_chk, lh_chk, ink = GC._work(a, h1000, P)
    assert abs(s_chk - s) < 1e-9 and np.array_equal(ink.shape, g8.shape)
    Z = max(2, min(4, 1100 // max(g8.shape)))
    im = zoom(g8, Z); save(im, out, '4a_working_copy.png', f'4a · working copy {g8.shape[1]}×{g8.shape[0]} (letters ≈{lh:.0f} px)')
    vis = np.full(g8.shape + (3,), 245, np.uint8); vis[ink > 0] = (30, 30, 30); vis[(rawink > 0) & (ink == 0)] = (245, 150, 150)
    im = zoom(vis, Z); dr = ImageDraw.Draw(im)
    cand = np.argwhere(ink > 0); Y, X = cand[np.argmin(((cand - np.array(ink.shape) / 2) ** 2).sum(1))]
    dr.rectangle([X * Z, Y * Z, (X + 1) * Z, (Y + 1) * Z], outline=(255, 0, 0), width=3)
    dr.rectangle([(X - win // 2) * Z, (Y - win // 2) * Z, (X + win // 2 + 1) * Z, (Y + win // 2 + 1) * Z], outline=(255, 0, 0), width=3)
    info['working_copy'] = dict(scale=round(s, 4), size=[g8.shape[1], g8.shape[0]], letter_px=round(lh, 1), window=win)
    save(im, out, '4b_ink_mask.png', f'4b · ink mask ({win}×{win} window; red = dropped blobs)')

    # 5 · rotation search: rows of ink pile up
    score, warp, pad = score_fn(ink, axis=1, shear=False)
    coarse = np.arange(-P['angle_range'], P['angle_range'] + 0.01, 1.0); sc = [score(t) for t in coarse]
    b0 = coarse[int(np.argmax(sc))]; fine = np.arange(b0 - 1.0, b0 + 1.01, 0.1); rot = float(max(fine, key=score))
    m = GC.measure(a, P); assert abs(m['rotation'] - rot) < 1e-6, (m['rotation'], rot)
    trials = [0.0, round(rot / 2), rot, round(rot) + 10]
    tiles = []
    for t in trials:
        r = warp(t)[pad:-pad, pad:-pad] > 0
        img = Image.fromarray(with_row_profile(r)).convert('RGB'); img = img.resize((img.width * 2, img.height * 2), Image.NEAREST)
        c = Image.new('RGB', (img.width, img.height + 34), 'white'); c.paste(img, (0, 34))
        ImageDraw.Draw(c).text((4, 2), f'turn {t:.1f}°: score {score(t) / max(sc):.2f}', font=FB, fill=(200, 0, 0) if t == rot else (0, 0, 0))
        tiles.append(c)
    tw, th = max(t.width for t in tiles), max(t.height for t in tiles)
    row = Image.new('RGB', (2 * tw + 20, 2 * th + 20), 'white')
    for i, t in enumerate(tiles): row.paste(t, ((i % 2) * (tw + 20), (i // 2) * (th + 20)))
    save(row, out, '5a_rotation_trials.png', '5a · rotation trials (bars = ink per row)')
    cur = plot_curve(coarse, sc, rot, 'trial turn (degrees)', str(out / '_tmp.png'))
    save(cur, out, '5b_rotation_score.png', f'5b · rotation score, all {len(coarse)} + {len(fine)} trials')
    info['rotation'] = dict(best=round(rot, 2), coarse_best=float(b0), trials=len(coarse) + len(fine))

    # 6 · slant: upright strokes, column profile
    Hc, Wc = ink.shape
    R = cv2.getRotationMatrix2D((Wc / 2, Hc / 2), rot, 1.0); lev = cv2.warpAffine(ink, R, (Wc, Hc), flags=cv2.INTER_NEAREST)
    k = max(3, int(round(0.7 * lh))); stems = cv2.morphologyEx(lev, cv2.MORPH_OPEN, np.ones((k, 1), np.uint8))
    vis = np.full((Hc, Wc, 3), 245, np.uint8); vis[lev > 0] = (170, 170, 170); vis[stems > 0] = (200, 0, 150)
    im = zoom(vis, Z); save(im, out, '6a_upright_strokes.png', f'6a · levelled; upright strokes ≥{k} px tall (magenta)')
    score2, warp2, pad2 = score_fn(stems, axis=0, shear=True)
    coarse2 = np.arange(-P['shear_range'], P['shear_range'] + 0.01, 1.0); sc2 = [score2(t) for t in coarse2]
    b2 = coarse2[int(np.argmax(sc2))]; fine2 = np.arange(b2 - 1.0, b2 + 1.01, 0.1); sl = float(max(fine2, key=score2))
    assert abs(m['slant'] - sl) < 1e-6
    tiles = []
    for t in (sl - 15, sl, sl + 15):
        r = warp2(t)[pad2:-pad2, pad2:-pad2] > 0
        ys_ = np.nonzero(stems.any(1))[0]; r = r[max(0, ys_.min() - 12):ys_.max() + 13]   # only the rows that have strokes
        base_rgb = np.dstack([255 - 255 * r.astype(np.uint8)] * 3)
        img = Image.fromarray(with_col_profile(base_rgb, r)).convert('RGB'); img = img.resize((img.width * 2, img.height * 2), Image.NEAREST)
        c = Image.new('RGB', (img.width, img.height + 34), 'white'); c.paste(img, (0, 34))
        ImageDraw.Draw(c).text((4, 2), f'slant {t:.1f}°: score {score2(t) / max(sc2):.2f}', font=FB, fill=(200, 0, 0) if t == sl else (0, 0, 0))
        tiles.append(c)
    row = Image.new('RGB', (sum(t.width for t in tiles) + 20, max(t.height for t in tiles)), 'white'); x = 0
    for t in tiles: row.paste(t, (x, 0)); x += t.width + 10
    save(row, out, '6b_slant_trials.png', '6b · slant trials (bars = stroke ink per column)')
    info['slant'] = dict(best=round(sl, 2), stroke_min_px=k)

    # 7 · warp (rotation + slant), then width fix from letter shape
    c = np.array([W / 2, H / 2])
    Rm = np.vstack([cv2.getRotationMatrix2D(tuple(c), rot, 1.0), [0, 0, 1]]); t_ = np.tan(np.radians(sl))
    A = np.array([[1, t_, -t_ * c[1]], [0, 1, 0], [0, 0, 1]]) @ Rm

    def place(M):
        cs = np.array([[0, 0, 1], [W, 0, 1], [W, H, 1], [0, H, 1]], float).T; q = (M @ cs)[:2]
        x0, y0 = q.min(1); x1, y1 = q.max(1)
        return np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]]) @ M, int(np.ceil(x1 - x0)), int(np.ceil(y1 - y0))
    A1, ow, oh = place(A)
    o1 = cv2.warpAffine(a, A1[:2], (ow, oh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1.0)
    asp = GL.letter_aspect(o1, {'work_long_edge': 2000})
    stretch = float(np.clip(P['target_letter_aspect'] / asp, 1.0, P['max_width_stretch'])) if asp else 1.0
    save(Image.fromarray(np.uint8(np.clip(o1, 0, 1) * 255)).convert('RGB'), out, '7a_turned.png',
         f'7a · turned {rot:.1f}° + slant {sl:.1f}° (letter width/height ' + (f'{asp:.2f}' if asp else 'not measured') + ')')
    o, u, fl = GC.apply(a, P)
    assert abs(u['width_stretch'] - stretch) < 1e-9
    save(Image.fromarray(np.uint8(o * 255)).convert('RGB'), out, '7b_width_fix.png',
         f'7b · width ×{stretch:.2f} (target letter shape 0.83)')
    info['width'] = dict(letter_aspect=round(float(asp), 3) if asp else None, stretch=round(stretch, 3))

    # 8 · self-check: G measures the rotation again on its own output
    m2 = u['check']; ok_ = (m2 is not None) and abs(m2['rotation']) <= P['check_deg']
    ink2 = GC._work(o, m2['letter_h1000'], P)[2] if m2 else None
    if ink2 is not None:
        img = Image.fromarray(with_row_profile(ink2 > 0)).convert('RGB'); img = img.resize((img.width * 2, img.height * 2), Image.NEAREST)
        save(img, out, '8_self_check.png', f'8 · self-check: re-measured turn {m2["rotation"]:.1f}° (≤ {P["check_deg"]}° → {"keep" if ok_ else "reject"})')
    info['self_check'] = dict(remeasured=None if m2 is None else round(m2['rotation'], 2), passed=bool(ok_), closeup_failed=bool(fl))
    info['same_as_pipeline_output'] = bool(full_out.shape == o.shape and np.allclose(full_out, o, atol=1e-6))
    (out / '_tmp.png').unlink(missing_ok=True)
    json.dump(info, open(out / 'numbers.json', 'w'), indent=1, default=float)
    print(z, json.dumps(info, default=float))


for z in (6, 8):
    run(z)
