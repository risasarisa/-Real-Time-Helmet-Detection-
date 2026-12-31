"""กราฟ FPS และความแม่นยำบน test set ของ Nano กับ Small: python plot.py"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

models = ["YOLO26n", "YOLO26s"]
fps, fps_std = [16.26, 8.09], [1.25, 0.11]
metrics = {"Precision": [0.920, 0.943], "Recall": [0.864, 0.885],
           "mAP@50": [0.923, 0.938], "mAP@50-95": [0.742, 0.788]}

fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.5), gridspec_kw={"width_ratios": [1, 2]})
bars = a.bar(models, fps, yerr=fps_std, capsize=5, color=["#1f77b4", "#ff7f0e"])
a.bar_label(bars, fmt="%.2f", label_type="center")
a.set(title="Speed (3 runs, test.mp4)", ylabel="FPS")
for i, (m, color) in enumerate(zip(models, ["#1f77b4", "#ff7f0e"])):
    x = [k + (i - 0.5) * 0.4 for k in range(len(metrics))]
    r = b.bar(x, [v[i] for v in metrics.values()], 0.4, label=m, color=color)
    b.bar_label(r, fmt="%.3f", fontsize=8)
b.set_xticks(range(len(metrics)), metrics.keys())
b.set(title="Accuracy on test set (mean of 4 classes)", ylabel="Score", ylim=(0, 1.15))
b.legend(ncol=2, loc="upper center")
plt.tight_layout()
plt.savefig("speed_vs_accuracy.png", dpi=200)
