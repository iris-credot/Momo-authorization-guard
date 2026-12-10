import sys; sys.path.insert(0, "/home/claude/project")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from experiments import newcombe
z = 1.6449
ns = list(range(10, 301, 2))
h0 = [newcombe(0, n, 0, n, z)[1]*100 for n in ns]
h1 = [newcombe(1, n, 0, n, z)[1]*100 for n in ns]
need5 = next(n for n in range(10, 1000) if newcombe(0, n, 0, n, z)[1]*100 < 5)
need5_1 = next(n for n in range(10, 1000) if newcombe(1, n, 0, n, z)[1]*100 < 5)
print("n for 5pp (0 fails):", need5, " (1 fail):", need5_1)
plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 9})
fig, ax = plt.subplots(figsize=(3.4, 1.95), dpi=300)
ax.plot(ns, h0, color="black", lw=1.4, label="0 failures in both languages")
ax.plot(ns, h1, color="black", lw=1.2, ls="--", label="1 failure in one language")
for m in (5, 10):
    ax.axhline(m, color="#888888", lw=0.8, ls=":")
    ax.text(300, m + 0.4, f"±{m} pp margin", ha="right", va="bottom", fontsize=8, color="#444444")
ax.axvline(50, color="#888888", lw=0.8)
ax.text(54, 17.5, "this study:\n50 cases", fontsize=8, va="top", color="#444444")
ax.set_xlabel("Attack cases per language")
ax.set_ylabel("Upper 90% bound of ASR\ndifference (pp)")
ax.set_xlim(10, 300); ax.set_ylim(0, 20)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=7.5, loc="upper right", bbox_to_anchor=(1.0, 0.92))
fig.tight_layout(pad=0.3)
fig.savefig("fig/fig2.png")
