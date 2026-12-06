"""How main G decides letters are 'too tall' (geometry_lines._letter_height), drawn for D10 40 deg at 1x, 3x, 6x.
Row per size: each round of the loop = blobs on the copy (green kept, red too tall) + height histogram with the
40 px limit, and the rule: too tall > 15% of kept AND >= 10 -> halve the copy and measure again."""
import sys, glob, yaml, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'tools'))
import numpy as np, cv2
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from skimage.filters import threshold_sauvola
from experiments._common import load_gray_float32
from modules import geometry_lines as GL
from make_g_size_limits_figure import resize_text
cfg = yaml.safe_load(open(ROOT / 'configs/geometry_lines_frozen.yaml'))['lines']; P = {**GL.DEFAULTS, **cfg}
base = load_gray_float32(Path(glob.glob(str(ROOT / 'data/photos/*/D10_a40_uniform_sharp.jpg'))[0]), 2000)
OUT = ROOT / 'guide/figures/too_tall'; OUT.mkdir(parents=True, exist_ok=True)
info = {}
for z in (1, 3, 6):
    a = resize_text(base, z) if z != 1 else base
    H0, W0 = a.shape; s = min(1.0, 1000 / max(H0, W0))
    g8 = cv2.resize(np.uint8(np.rint(a * 255)), (round(W0 * s), round(H0 * s)), interpolation=cv2.INTER_AREA)
    hmax, wmax = 0.04 * g8.shape[0], 0.06 * g8.shape[1]
    rounds, d, img = [], 1, g8
    while True:
        t = threshold_sauvola(img, window_size=int(P['sauvola_window']) | 1, k=float(P['sauvola_k']))
        n, _, st, _ = cv2.connectedComponentsWithStats((img < t).astype(np.uint8), 8)
        Hh, Ww, A = st[1:, 3], st[1:, 2], st[1:, 4]
        keep = (Hh >= 3) & (Hh <= hmax) & (Ww <= wmax) & (A >= 4); tall = Hh > hmax
        share = tall.sum() / max(1, keep.sum())
        stop = tall.sum() < P['too_tall_min'] or tall.sum() <= P['too_tall_ratio'] * max(1, keep.sum()) or d >= 8
        rounds.append(dict(d=d, img=img, st=st[1:], keep=keep, tall=tall, share=share, stop=stop,
                           median=float(np.median(Hh[keep])) if keep.any() else 0.0))
        if stop: break
        d *= 2; img = cv2.resize(g8, (max(8, round(g8.shape[1] / d)), max(8, round(g8.shape[0] / d))), interpolation=cv2.INTER_AREA)
    h_final = rounds[-1]['median'] * rounds[-1]['d']
    assert abs(h_final - GL._letter_height(g8, P)) < 1e-6
    R = len(rounds)
    fig, ax = plt.subplots(2, R, figsize=(max(9.5, 4.6 * R), 8.6), dpi=100, squeeze=False,
                           gridspec_kw={'height_ratios': [3, 1.4]})
    for j, r in enumerate(rounds):
        rgb = cv2.cvtColor(r['img'], cv2.COLOR_GRAY2RGB)
        lw = max(1, round(3 / r['d']))
        for (x, y, w, h, _), k_, t_ in zip(r['st'], r['keep'], r['tall']):
            if k_: cv2.rectangle(rgb, (x, y), (x + w, y + h), (0, 170, 0), lw)
            elif t_: cv2.rectangle(rgb, (x, y), (x + w, y + h), (230, 0, 0), lw + 1)
        ax[0, j].imshow(rgb, interpolation='nearest'); ax[0, j].axis('off')
        ttl = f'round {j + 1}: copy {r["img"].shape[1]}×{r["img"].shape[0]}' + ('' if r['d'] == 1 else f' (1/{r["d"]})')
        ax[0, j].set_title(ttl, fontsize=11)
        Hh = r['st'][:, 3]; show = r['keep'] | r['tall']
        bins = np.arange(0, 122, 2)
        ax[1, j].hist(Hh[r['keep']], bins=bins, color='#2a9d2a', label=f'kept {r["keep"].sum()}')
        ax[1, j].hist(Hh[r['tall']], bins=bins, color='#e00000', label=f'too tall {r["tall"].sum()}')
        ax[1, j].axvline(hmax, color='k', ls='--', lw=1.2); ax[1, j].text(hmax + 1, ax[1, j].get_ylim()[1] * 0.85, '40 px limit', fontsize=9)
        far = int((Hh[r['tall']] > 120).sum()); ax[1, j].set_xlim(0, 120)
        if far: ax[1, j].text(118, ax[1, j].get_ylim()[1] * 0.5, f'+{far} taller than 120\n(page edge etc.) →', fontsize=8, ha='right', color='#e00000')
        ax[1, j].set_xlabel('blob height (px on this copy)'); ax[1, j].legend(fontsize=9, loc='upper right')
        verdict = (f'too tall = {r["tall"].sum()} / kept {r["keep"].sum()} = {100 * r["share"]:.0f}%  → '
                   + ('stop' if r['stop'] else 'over 15% → halve the copy'))
        ax[1, j].set_title(verdict, fontsize=10, color='#b00000' if not r['stop'] else '#006400')
    fig.suptitle(f'{z}× text: letter height = median {rounds[-1]["median"]:.0f} px × {rounds[-1]["d"]} = {h_final:.0f} px on the 1000 px copy',
                 fontsize=14, fontweight='bold')
    fig.tight_layout(); fig.savefig(OUT / f'too_tall_{z}x.png'); plt.close(fig)
    info[f'{z}x'] = [dict(copy=list(r['img'].shape[::-1]), kept=int(r['keep'].sum()), too_tall=int(r['tall'].sum()),
                          share=round(float(r['share']), 3), median=r['median'], stop=bool(r['stop'])) for r in rounds] + [dict(letter_height=h_final)]
json.dump(info, open(OUT / 'numbers.json', 'w'), indent=1)
print(json.dumps(info))
