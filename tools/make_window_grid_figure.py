"""Blob-height distributions for several window sizes x text sizes, on G's 1000 px copy (no shrinking)."""
import sys, glob
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'tools'))
import numpy as np, cv2
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from skimage.filters import threshold_sauvola
from experiments._common import load_gray_float32
from make_g_size_limits_figure import resize_text
WINDOWS = [31, 63, 125, 249]
SIZES = [0.3, 1.0, 3.0, 6.0, 8.0]

def window_stats(g8, W):
    """Blobs with window W; 'not a letter' limits scale with the window (40 px at 31)."""
    k = W / 31
    t = threshold_sauvola(g8, window_size=W, k=0.2)
    n, _, st, _ = cv2.connectedComponentsWithStats((g8 < t).astype(np.uint8), 8)
    H, Wd, A = st[1:, 3], st[1:, 2], st[1:, 4]
    hmin, hmax, wmax = 3 * k, 40 * k, 60 * k
    keep = (H >= hmin) & (H <= hmax) & (Wd <= wmax) & (A >= 4 * k * k)
    hk = H[keep].astype(float)
    med = float(np.median(hk)) if len(hk) else 0.0
    q1, q3 = (np.percentile(hk, [25, 75]) if len(hk) else (0, 0))
    spread = float((q3 - q1) / med) if med else 9.9          # IQR / median: low = one tight peak
    too_tall = int((H > hmax).sum())
    return dict(H=H, keep=keep, med=med, spread=spread, kept=int(keep.sum()), too_tall=too_tall,
                tall_frac=too_tall / max(1, keep.sum()), hmax=hmax)

if __name__ == '__main__':
    base = load_gray_float32(Path(glob.glob(str(ROOT / 'data/photos/*/D01_a40_uniform_sharp.jpg'))[0]), 2000)
    fig, ax = plt.subplots(len(SIZES), len(WINDOWS), figsize=(4 * len(WINDOWS), 2.6 * len(SIZES)))
    for i, z in enumerate(SIZES):
        a = resize_text(base, z) if z != 1 else base
        g8 = cv2.resize(np.uint8(a * 255), (a.shape[1] // 2, a.shape[0] // 2), interpolation=cv2.INTER_AREA)
        for j, W in enumerate(WINDOWS):
            s = window_stats(g8, W); x = ax[i, j]
            top = max(60, int(np.percentile(s['H'], 99)) + 5)
            bins = np.linspace(0, top, 50)
            x.hist(np.clip(s['H'][s['keep']], 0, top), bins=bins, color='#2a9d55')
            x.hist(np.clip(s['H'][~s['keep'] & (s['H'] >= 3)], 0, top), bins=bins, color='#d62828', alpha=0.7)
            x.axvline(s['hmax'], color='#d62828', ls=':', lw=1)
            x.set_title(f"{z:g}× text · window {W}", fontsize=10, fontweight='bold')
            x.text(0.98, 0.95, f"kept {s['kept']}  too tall {s['too_tall']}\nmedian {s['med']:.0f}px  spread {s['spread']:.2f}",
                   transform=x.transAxes, ha='right', va='top', fontsize=8.5, family='monospace')
            x.spines[['top', 'right']].set_visible(False); x.tick_params(labelsize=7)
            print(f"{z:>4}x W{W:>3}: kept {s['kept']:4d} too_tall {s['too_tall']:3d} ({s['tall_frac']:.2f}) median {s['med']:5.1f} spread {s['spread']:.2f}")
    fig.supxlabel('blob height (px, 1000 px copy) — green kept, red rejected, dotted = "too tall" limit (scales with window)')
    fig.tight_layout(); fig.savefig(ROOT / 'guide/figures/g_window_grid.png', dpi=85); print('saved')
