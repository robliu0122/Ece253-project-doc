# B v2 experiment (per-strip blur strength) — NOT adopted

Dev pages only (36 blurry photos), pipeline B -> G (lines), 16 pt CER, median per doc then mean.

| Variant | 0° uniform | 0° shadow | 20° uniform | 20° shadow | 40° uniform | 40° shadow | All | Page, all |
|---|---|---|---|---|---|---|---|---|
| frozen B (gamma 0) | 15.8 | 43.5 | 24.5 | 40.8 | 45.3 | 72.5 | 40.6 | 62.9 |
| strips, relative, gamma 1 | 28.0 | 43.4 | 26.4 | 40.9 | 46.6 | 67.7 | 43.7 | 63.1 |
| strips, relative, gamma 2 | 25.5 | 42.1 | 28.3 | 42.6 | 47.1 | 69.3 | 43.5 | 63.6 |
| strips, absolute, gamma 1 | 17.0 | 43.5 | 25.6 | 36.9 | 43.1 | 65.5 | 40.2 | 60.4 |
| strips, absolute, gamma 2 | 21.7 | 45.7 | 28.5 | 39.2 | 39.9 | 63.8 | 41.6 | 59.9 |
| strips, absolute, gamma 3 | 22.7 | 50.3 | 30.3 | 45.6 | 40.6 | 67.6 | 44.5 | 60.2 |

Helps 40° a little, hurts 0°; overall change is within noise (40.6 -> 40.2). The per-strip blur
measure is weak (sharp ~4.4 vs blurry ~5.4 in the page middle; side strips mix in background).
Frozen B stays final. Not run on test pages.
