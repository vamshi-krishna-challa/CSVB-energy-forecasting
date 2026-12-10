"""Fig. 2: SSA spectrum and w-correlations of the 24 months before the first forecast origin (K = 12).
Run from the colab/ folder:  python ../figure1/make_fig2_ssa_spectrum.py"""
import os, sys
sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import CSVB_revision_colab as C

y = C.load_series(C.CONFIG)[1][:24]
x = (y - y.min()) / (y.max() - y.min())
s, W = C.w_correlation(x, 12)
share = 100 * s ** 2 / np.sum(s ** 2)
U = np.linalg.svd(np.column_stack([x[j:j + 12] for j in range(len(x) - 11)]), full_matrices=False)[0]
def period(u):
    u = u - u.mean(); F = np.abs(np.fft.rfft(u, n=1200)); f = np.fft.rfftfreq(1200); return 1 / f[np.argmax(F[1:]) + 1]
print("variance shares %:", np.round(share[:6], 1), "| periods of eigenvectors 2-5 (months):", [round(period(U[:, i]), 1) for i in range(1, 5)])
plt.rcParams.update({"font.size": 8, "font.family": "serif", "savefig.dpi": 300, "savefig.bbox": "tight",
                     "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.3), gridspec_kw={"width_ratios": [1.25, 1]})
ax[0].bar(np.arange(1, len(share) + 1), share, color=["#1f5fa8"] + ["#c4472f"] * 2 + ["#9a9a9a"] * (len(share) - 3))
ax[0].set_yscale("log"); ax[0].set_xlabel("Eigentriple"); ax[0].set_ylabel("Variance share (%)")
ax[0].set_title("(a) SSA spectrum, K = 12, months 1–24", loc="left")
im = ax[1].imshow(np.abs(W), cmap="Greys", vmin=0, vmax=1)
ax[1].set_xticks(range(8)); ax[1].set_xticklabels(range(1, 9)); ax[1].set_yticks(range(8)); ax[1].set_yticklabels(range(1, 9))
ax[1].set_title("(b) |w-correlation|", loc="left"); ax[1].spines[:].set_visible(True); fig.colorbar(im, ax=ax[1], fraction=0.046)
fig.savefig("fig_ssa_spectrum_pre.png")
