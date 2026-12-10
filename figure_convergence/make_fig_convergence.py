"""Training-convergence figure for the revised CSVB (early stopping, beta warm-up).
Run from this folder:  python make_fig_convergence.py ../colab/data1_clean.csv
Left/middle: training curves at the last forecast origin (training months 1-52) for the
five seeds. Right: epochs run and best (restored) epoch at every rolling origin."""
import sys, os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "colab"))
os.environ["CSVB_RUN"] = "none"
import CSVB_revision_colab as C
data = sys.argv[1] if len(sys.argv) > 1 else "../colab/data1_clean.csv"
labels, y = C.load_series(dict(C.CONFIG, data_path=data))
seeds = C.CONFIG["seeds"]; N = len(y); first = C.CONFIG["first_target"]
hists, best = [], []
for s in seeds:
    m = C.CSVB(seed=s); m.fit(y[:N-1]); hists.append(m.hist); best.append(m.best_epoch)
runs = {o: [] for o in range(first, N)}; bests = {o: [] for o in range(first, N)}
for o in (range(first, N) if not os.path.exists("convergence_data.npz") else []):
    for s in seeds:
        m = C.CSVB(seed=s); m.fit(y[:o]); runs[o].append(m.epochs_run); bests[o].append(m.best_epoch)
if os.path.exists("convergence_data.npz"):
    _z=np.load("convergence_data.npz"); runs={o:list(r) for o,r in zip(range(first,N),_z["runs"])}; bests={o:list(b) for o,b in zip(range(first,N),_z["bests"])}
np.savez("convergence_data.npz", runs=np.array([runs[o] for o in runs]), bests=np.array([bests[o] for o in bests]))
plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.linewidth": 0.6})
fig = plt.figure(figsize=(3.5, 3.6)); gs = fig.add_gridspec(2, 2, height_ratios=[1, 1])
ax = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
cols = plt.cm.viridis(np.linspace(0, 0.85, len(seeds)))
for h, b, c, s in zip(hists, best, cols, seeds):
    e = np.arange(1, len(h["mse"]) + 1)
    ax[0].plot(e, 100*np.array(h["train"]), color=c, lw=0.9, label=f"seed {s}")
    ax[0].plot(e, 100*np.array(h["val"]), color=c, lw=0.9, ls="--")
    ax[0].axvline(b, color=c, lw=0.5, ls=":")
    ax[1].plot(e, h["kl"], color=c, lw=0.9)
ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Loss (scaled, ×10$^{-2}$)")
ax[0].set_title("(a) Objective (—), val. MSE (--)", fontsize=7)
ax[1].axvspan(0, 50, color="0.9", lw=0); ax[1].text(25, ax[1].get_ylim()[1]*0.9, "β warm-up", ha="center", fontsize=6)
ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("KL (nats)"); ax[1].set_title("(b) Raw KL term", fontsize=7)
o = np.array(list(runs)); R = np.array([runs[k] for k in o]); B = np.array([bests[k] for k in o])
lab = [labels[k] for k in o]
ax[2].plot(o, R.mean(1), "o-", ms=2.2, lw=0.9, color="C0", label="epochs run")
ax[2].fill_between(o, R.min(1), R.max(1), color="C0", alpha=0.15, lw=0)
ax[2].plot(o, B.mean(1), "s-", ms=2.2, lw=0.9, color="C3", label="best epoch (restored)")
ax[2].fill_between(o, B.min(1), B.max(1), color="C3", alpha=0.15, lw=0)
tk=[i for i in range(len(o)) if lab[i].startswith("Jan")]; ax[2].set_xticks(o[tk]); ax[2].set_xticklabels([lab[i] for i in tk])
ax[2].set_ylabel("Epoch"); ax[2].set_xlabel("Forecast target month"); ax[2].set_title("(c) Early stopping per origin", fontsize=7)
ax[2].legend(fontsize=5.5, frameon=False)
for a in ax: a.grid(alpha=0.25, lw=0.4)
fig.tight_layout(pad=0.3, w_pad=0.6, h_pad=0.6)
fig.savefig("fig_training_convergence.png", dpi=400)
print("final origin: epochs run", [len(h['mse']) for h in hists], "best", best)
print("all origins: mean epochs run %.0f, mean best epoch %.0f" % (R.mean(), B.mean()))
