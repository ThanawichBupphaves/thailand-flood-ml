import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch, FancyArrowPatch
plt.rcParams["font.family"] = "Inter"
TRAIN, VAL, TEST, INK, MUTED = "#a9c9f0", "#1baf7a", "#eb6834", "#0b0b0b", "#52514e"
seasons, regs = ["2024", "2025", "2026"], ["R1", "R2", "R3", "R4"]

fig, axes = plt.subplots(1, 3, figsize=(16, 6.2), gridspec_kw={"wspace": 0.42})

def grid(ax, colour, text, title, foot):
    for j, r in enumerate(regs):
        ax.text(j + 0.5, 3.12, r, ha="center", va="bottom", fontsize=11, fontweight="bold", color=INK)
        for i, s in enumerate(seasons):
            c = colour(s, r); y = 2 - i
            ax.add_patch(Rectangle((j + 0.05, y + 0.05), 0.9, 0.9, facecolor=c, edgecolor="white", lw=2))
            t = text(s, r)
            if t: ax.text(j + 0.5, y + 0.5, t, ha="center", va="center", fontsize=8.5,
                          color="white" if c in (TEST, VAL) else INK)
    for i, s in enumerate(seasons):
        ax.text(-0.1, 2 - i + 0.5, s, ha="right", va="center", fontsize=11, color=INK)
    ax.set_xlim(-0.8, 4.1); ax.set_ylim(-2.3, 4.05); ax.axis("off")
    ax.text(-0.8, 4.0, title, fontsize=13, fontweight="bold", color=INK, va="top")
    ax.text(-0.8, -0.2, foot, fontsize=10, color=INK, va="top", linespacing=1.55)

grid(axes[0], lambda s, r: TEST if s == "2026" else TRAIN,
     lambda s, r: "locked" if s == "2026" else "",
     "1 · Lock away the test season",
     "The 2026 maps are hidden. Everything\nbelow uses only 2024 and 2025.")

grid(axes[1], lambda s, r: TEST if s == "2026" else (VAL if r == "R4" else TRAIN),
     lambda s, r: "locked" if s == "2026" else ("check" if r == "R4" else ""),
     "2 · Try each setting on the training data",
     "For each setting: learn on 3 regions, check on\nthe 4th, and repeat so every region is checked\nonce. Settings tried for the random forest:\nsmallest group of 5, 20, 50, 100 or 200 squares.\nKeep the one with the smallest average error.")

grid(axes[2], lambda s, r: TEST if s == "2026" else TRAIN,
     lambda s, r: "scored\nonce" if s == "2026" else "",
     "3 · Retrain and predict 2026 once",
     "Retrain with the chosen setting on all of\n2024 and 2025, predict 2026, and score it\nagainst the 2026 maps. This is the only time\nthe 2026 maps are used.")

for a, b in [(axes[0], axes[1]), (axes[1], axes[2])]:
    p0 = a.transData.transform((4.05, 1.5)); p1 = b.transData.transform((-0.75, 1.5))
    f0, f1 = fig.transFigure.inverted().transform(p0), fig.transFigure.inverted().transform(p1)
    fig.add_artist(FancyArrowPatch(f0, f1, transform=fig.transFigure, arrowstyle="-|>", mutation_scale=18, color="#6b6b6b", lw=1.6))

fig.legend(handles=[Patch(color=TRAIN, label="training: the model learns from it"),
                    Patch(color=VAL, label="validation: used to choose the setting"),
                    Patch(color=TEST, label="test: hidden until the very end")],
           loc="lower center", ncol=3, frameon=False, fontsize=11, bbox_to_anchor=(0.5, -0.01))
fig.savefig("readme_validation.png", dpi=200, bbox_inches="tight", facecolor="white")
print("ok")
