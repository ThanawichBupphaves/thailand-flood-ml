import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
plt.rcParams["font.family"] = "Inter"
TRAIN, TEST, NONE, INK = "#a9c9f0", "#eb6834", "#ececec", "#0b0b0b"
seasons = ["2024", "2025", "2026"]

def panel(fname, cols, colour_text, note, grey=False):
    w = 1.25 * len(cols) + 3.6
    fig, ax = plt.subplots(figsize=(w, 3.4))
    for j, c in enumerate(cols):
        ax.text(j + 0.5, 3.1, c, ha="center", va="bottom", fontsize=11 if len(c) < 5 else 9.5, fontweight="bold", color=INK)
        for i, s in enumerate(seasons):
            col, txt = colour_text(s, c); y = 2 - i
            ax.add_patch(Rectangle((j + 0.05, y + 0.05), 0.9, 0.9, facecolor=col, edgecolor="white", lw=2))
            if txt:
                ax.text(j + 0.5, y + 0.5, txt, ha="center", va="center", fontsize=9 if "\n" not in txt else 8,
                        color="white" if col == TEST else INK)
    for i, s in enumerate(seasons):
        ax.text(-0.1, 2 - i + 0.5, s, ha="right", va="center", fontsize=11, color=INK)
    ax.text(len(cols) + 0.35, 1.5, note, ha="left", va="center", fontsize=10.5, color=INK, linespacing=1.6)
    h = [Patch(color=TRAIN, label="learns from it"), Patch(color=TEST, label="hidden, then used to check")]
    if grey: h.append(Patch(color=NONE, label="almost empty maps"))
    ax.legend(handles=h, loc="upper left", bbox_to_anchor=(-0.02, -0.02), ncol=len(h), frameon=False, fontsize=10)
    ax.set_xlim(-0.8, w - 0.8); ax.set_ylim(-0.1, 3.6); ax.axis("off")
    fig.savefig(fname, dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)

regs = ["R1", "R2", "R3", "R4"]
panel("readme_test1.png", regs, lambda s, c: (TEST, "test") if s == "2026" else (TRAIN, "train"),
      "One round shown: 2026 hidden.\nThere are 3 rounds,\none for each season.")
panel("readme_test2.png", regs, lambda s, c: (TEST, "test") if c == "R1" else (TRAIN, "train"),
      "One round shown: R1 hidden.\nThere are 4 rounds,\none for each region.")
panel("readme_test3.png", regs + ["Bangkok,\neast"],
      lambda s, c: ((TEST, "test") if s == "2026" else (NONE, "almost\nempty")) if c.startswith("Bangkok") else (TRAIN, "train"),
      "Done once.\nBangkok and the east are\noutside the study area.", grey=True)
print("ok")
