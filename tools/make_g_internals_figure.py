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

def inside(a, window=31):
    """G's first look (1000 px copy, before any rescale)."""
    s = 1000 / max(a.shape)
    g8 = cv2.resize(np.uint8(np.rint(a * 255)), (round(a.shape[1] * s), round(a.shape[0] * s)), interpolation=cv2.INTER_AREA)
    h, w = g8.shape
    ink = (g8 < threshold_sauvola(g8, window_size=window, k=0.2)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    H, W, A = st[1:, 3], st[1:, 2], st[1:, 4]
    keep = (H >= 3) & (H <= 0.04 * h) & (W <= 0.06 * w) & (A >= 4)
    # hollowness: ink pixels inside letter-sized-or-bigger blobs' boxes vs the box area
    big = (H >= 8)
    fill = float(np.median(A[big] / (H[big] * W[big]))) if big.any() else np.nan
    return g8, ink, H, keep, dict(blobs=int(n - 1), kept=int(keep.sum()), too_tall=int((H > 0.04 * h).sum()),
                                  specks=int(((H < 3) | (A < 4)).sum()), median_kept=float(np.median(H[keep])) if keep.any() else np.nan,
                                  ink_pct=100 * float(ink.mean()), fill=fill)

if __name__ == '__main__':
    fig, ax = plt.subplots(3, len(CASES), figsize=(4.2 * len(CASES), 10.5), gridspec_kw={'height_ratios': [1.1, 1, 0.75]})
    rows = []
    for j, (name, a) in enumerate(CASES):
        g8, ink, H, keep, sig = inside(a)
        o, u, fl = GL.apply(a, cfg)
        sig.update(lines=u.get('n_pieces'), inliers=u.get('n_inliers'), G='straightened' if not fl else 'gives up')
        rows.append((name, sig))
        hh, ww = ink.shape; c = ink[int(0.45 * hh):int(0.75 * hh), int(0.1 * ww):int(0.6 * ww)]
        ax[0, j].imshow(1 - c, cmap='gray', interpolation='nearest'); ax[0, j].set_title(name, fontsize=14, fontweight='bold'); ax[0, j].axis('off')
        ax[0, j].text(0.01, -0.06, 'ink mask, 31×31 window (crop)', transform=ax[0, j].transAxes, fontsize=10, color='#555')
        bins = np.arange(0, 61, 1)
        ax[1, j].hist(np.clip(H[keep], 0, 60), bins=bins, color='#2a9d55', label='kept')
        ax[1, j].hist(np.clip(H[~keep & (H >= 3)], 0, 60), bins=bins, color='#d62828', alpha=0.75, label='rejected (≥3 px)')
        if keep.any(): ax[1, j].axvline(sig['median_kept'], color='k', ls='--'); ax[1, j].text(sig['median_kept'] + 1, ax[1, j].get_ylim()[1] * 0.85, f"median {sig['median_kept']:.0f}px", fontsize=10)
        ax[1, j].axvline(40, color='#d62828', ls=':', lw=1); ax[1, j].text(40.5, ax[1, j].get_ylim()[1] * 0.6, '4% cap\n(40 px)', fontsize=8, color='#d62828')
        ax[1, j].set_xlabel('blob height (px, 1000 px copy)'); ax[1, j].spines[['top', 'right']].set_visible(False)
        if j == 0: ax[1, j].set_ylabel('blobs'); ax[1, j].legend(frameon=False, fontsize=9)
        ax[2, j].axis('off')
        txt = (f"blobs: {sig['blobs']}  (specks {sig['specks']})\nkept as letters: {sig['kept']}\nrejected too tall: {sig['too_tall']}\n"
               f"ink: {sig['ink_pct']:.1f}% of pixels\nletter fill: {sig['fill']:.2f}\ntext lines found: {sig['lines']}  (agree: {sig['inliers']})\nG: {sig['G']}")
        ax[2, j].text(0.0, 1.0, txt, va='top', fontsize=11.5, family='monospace', color='#a00' if sig['G'] == 'gives up' else '#063')
    fig.tight_layout(); fig.savefig(ROOT / 'guide/figures/g_internals.png', dpi=90)
    for name, sig in rows: print(name, sig)
