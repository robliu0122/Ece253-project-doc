"""What G sees inside at different text sizes: ink mask, blob-height histogram, and key signals."""
import sys, glob, yaml
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'tools'))
import numpy as np, cv2
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from skimage.filters import threshold_sauvola
from experiments._common import load_gray_float32
from modules import geometry_lines as GL
from make_g_size_limits_figure import resize_text
cfg = yaml.safe_load(open(ROOT / 'configs/geometry_lines_frozen.yaml'))['lines']
load = lambda pid: load_gray_float32(Path(glob.glob(str(ROOT / f'data/photos/*/{pid}.jpg'))[0]), 2000)
CASES = [('flat 0°, 1×', load('D01_a0_uniform_sharp')),
         ('tilted 40°, 1×', load('D01_a40_uniform_sharp')),
         ('tilted 40°, 3×', resize_text(load('D01_a40_uniform_sharp'), 3)),
         ('tilted 40°, 4×', resize_text(load('D01_a40_uniform_sharp'), 4)),
         ('tilted 40°, 6×', resize_text(load('D01_a40_uniform_sharp'), 6))]

def inside(a, window=31, div=1.0, cap=0.04, wcap=0.06):
    """G's first look (1000 px copy, before any rescale)."""
    s = 1000 / max(a.shape) / div
    g8 = cv2.resize(np.uint8(np.rint(a * 255)), (round(a.shape[1] * s), round(a.shape[0] * s)), interpolation=cv2.INTER_AREA)
    h, w = g8.shape
    ink = (g8 < threshold_sauvola(g8, window_size=window, k=0.2)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    H, W, A = st[1:, 3], st[1:, 2], st[1:, 4]
    keep = (H >= 3) & (H <= cap * h) & (W <= wcap * w) & (A >= 4)
    # hollowness: ink pixels inside letter-sized-or-bigger blobs' boxes vs the box area
    big = (H >= 8)
    fill = float(np.median(A[big] / (H[big] * W[big]))) if big.any() else np.nan
    return g8, ink, H, keep, dict(blobs=int(n - 1), kept=int(keep.sum()), too_tall=int((H > cap * h).sum()),
                                  specks=int(((H < 3) | (A < 4)).sum()), median_kept=float(np.median(H[keep])) if keep.any() else np.nan,
                                  ink_pct=100 * float(ink.mean()), fill=fill)

if __name__ == '__main__':
    import json
    sys.path.insert(0, str(ROOT / 'experiments'))
    from eval_big_text import variants
    R = json.load(open(ROOT / 'results/geometry_lines/big_text_dev.json'))
    Z = [3.0, 4.0, 6.0]
    cases = [(f'tilted 40°, {z:g}× · window fitted (×{z:g})', resize_text(load('D01_a40_uniform_sharp'), z), z) for z in Z]
    fig, ax = plt.subplots(3, 3, figsize=(13, 10.5), gridspec_kw={'height_ratios': [1.1, 1, 0.85]})
    for j, (name, a, z) in enumerate(cases):
        g8, ink, H, keep, sig = inside(a, div=z, cap=0.04 * z, wcap=0.06 * z)
        P = variants(z)['fit+2-line margin']
        o, u, fl = GL.apply(a, P)
        rr = [r for r in R if r['zoom'] == z]
        hh, ww = ink.shape; c = ink[int(0.3 * hh):int(0.9 * hh), int(0.0 * ww):int(0.9 * ww)]
        ax[0, j].imshow(1 - c, cmap='gray', interpolation='nearest'); ax[0, j].set_title(name, fontsize=12, fontweight='bold'); ax[0, j].axis('off')
        ax[0, j].text(0.01, -0.06, f'ink mask, window 31×31 on a 1/{z:g} copy = {int(31*z)}×{int(31*z)} on the photo', transform=ax[0, j].transAxes, fontsize=9, color='#555')
        bins = np.arange(0, 61, 1)
        ax[1, j].hist(np.clip(H[keep], 0, 60), bins=bins, color='#2a9d55', label='kept')
        ax[1, j].hist(np.clip(H[~keep & (H >= 3)], 0, 60), bins=bins, color='#d62828', alpha=0.75, label='rejected (≥3 px)')
        cap = 0.04 * z * g8.shape[0]
        if keep.any(): ax[1, j].axvline(sig['median_kept'], color='k', ls='--'); ax[1, j].text(sig['median_kept'] + 1, ax[1, j].get_ylim()[1] * 0.85, f"median {sig['median_kept']:.0f}px", fontsize=10)
        ax[1, j].axvline(cap, color='#d62828', ls=':', lw=1); ax[1, j].text(cap + 0.5, ax[1, j].get_ylim()[1] * 0.6, f'4% cap\n({cap:.0f} px)', fontsize=8, color='#d62828')
        ax[1, j].set_xlabel('blob height (px, fitted copy)'); ax[1, j].spines[['top', 'right']].set_visible(False)
        if j == 0: ax[1, j].set_ylabel('blobs'); ax[1, j].legend(frameon=False, fontsize=9)
        ax[2, j].axis('off')
        m = lambda k: 100 * np.mean([r[k] for r in rr]); ok = lambda k: sum(r[k + '_ok'] for r in rr)
        txt = (f"kept as letters: {sig['kept']}   too tall: {sig['too_tall']}\nletter fill: {sig['fill']:.2f}\n"
               f"text lines: {u.get('n_pieces')}  agree: {u.get('n_inliers')}\nthis photo: G {'straightened' if not fl else 'gives up (' + str(u.get('failure_reason')) + ')'}\n"
               f"12 photos, G straightens: now {ok('current')} → fitted {ok('fit+2-line margin')}\n"
               f"OCR visible-text error: no G {m('no G'):.1f}%\n   current G {m('current'):.1f}%  fitted G {m('fit+2-line margin'):.1f}%")
        ax[2, j].text(0.0, 1.0, txt, va='top', fontsize=10.5, family='monospace')
    fig.tight_layout(); fig.savefig(ROOT / 'guide/figures/g_internals_big_fitted.png', dpi=90); print('saved')
