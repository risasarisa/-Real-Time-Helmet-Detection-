"""กราฟเทียบ 3 สภาพ: python plot_conditions.py"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

conditions = ["Normal", "Low light", "Occluded"]
panels = {
    "mAP@50 (mean of 4 classes)": ([0.922, 0.868, 0.783], [0.938, 0.896, 0.802]),
    "Recall: helmet": ([0.884, 0.806, 0.739], [0.909, 0.870, 0.747]),
    "Recall: no-helmet": ([0.803, 0.626, 0.457], [0.825, 0.672, 0.487]),
}

fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=True)
for ax, (title, (nano, small)) in zip(axes, panels.items()):
    for offset, values, label in [(-0.2, nano, "YOLO26n"), (0.2, small, "YOLO26s")]:
        bars = ax.bar([i + offset for i in range(3)], values, 0.4, label=label)
        ax.bar_label(bars, fmt="%.2f", fontsize=8)
    ax.set_xticks(range(3), conditions)
    ax.set_title(title)
    ax.set_ylim(0, 1.15)
axes[0].legend(ncol=2, loc="upper center")
fig.suptitle("Test set: normal vs simulated low light vs simulated occlusion")
plt.tight_layout()
plt.savefig("conditions.png", dpi=200)
