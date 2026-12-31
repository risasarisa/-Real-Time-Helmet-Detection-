"""วัดความแม่นยำ 3 สภาพ (รัน split_data.py ก่อน): python evaluate.py"""
import shutil
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import yaml

root = Path("data").resolve()
out_dir = Path("results")
out_dir.mkdir(exist_ok=True)
cfg = yaml.safe_load((root / "data_split.yaml").read_text())


def lowlight(img, label):
    rng = np.random.default_rng(0)
    dark = img.astype(np.float32) * 0.25 + rng.normal(0, 5, img.shape)
    return np.clip(dark, 0, 255).astype(np.uint8)


def occluded(img, label):
    """บังด้านขวา 40% ของกรอบ helmet (2) และ no-helmet (3)"""
    h, w = img.shape[:2]
    out = img.copy()
    for line in label.read_text().splitlines() if label.exists() else []:
        v = line.split()
        if not v or int(v[0]) not in (2, 3):
            continue
        n = np.array(v[1:], dtype=float)
        if len(n) == 4:  # กรอบ: cx cy w h
            cx, cy, bw, bh = n
            x1, x2, y1, y2 = cx - bw / 2, cx + bw / 2, cy - bh / 2, cy + bh / 2
        else:            # polygon
            x1, x2, y1, y2 = n[::2].min(), n[::2].max(), n[1::2].min(), n[1::2].max()
        left = x2 - 0.4 * (x2 - x1)
        cv2.rectangle(out, (int(left * w), int(y1 * h)), (int(x2 * w), int(y2 * h)),
                      (114, 114, 114), -1)
    return out


for cond, change in [("lowlight", lowlight), ("occluded", occluded)]:
    base = root / f"test_{cond}"
    (base / "images").mkdir(parents=True, exist_ok=True)
    shutil.copytree(root / "test/labels", base / "labels", dirs_exist_ok=True)
    for path in (root / "test/images").glob("*.*"):
        img = cv2.imread(str(path))
        if img is None:
            continue
        label = root / "test/labels" / f"{path.stem}.txt"
        cv2.imwrite(str(base / "images" / path.name), change(img, label))
    new_cfg = dict(cfg, test=f"test_{cond}/images")
    (root / f"data_{cond}.yaml").write_text(yaml.safe_dump(new_cfg))


def evaluate():
    from ultralytics import YOLO
    rows = []
    yamls = {"normal": "data_split.yaml", "lowlight": "data_lowlight.yaml",
             "occluded": "data_occluded.yaml"}
    for name in ["yolo26n", "yolo26s"]:
        model = YOLO(f"weights/{name}.pt")
        for cond, file in yamls.items():
            res = model.val(data=str(root / file), split="test", imgsz=640, verbose=False)
            for i, c in enumerate(res.box.ap_class_index):
                p, r, ap50, ap = res.box.class_result(i)
                rows.append([name, cond, res.names[c], p, r, 2 * p * r / (p + r + 1e-9), ap50, ap])
    df = pd.DataFrame(rows, columns=["model", "condition", "class", "precision",
                                     "recall", "f1", "map50", "map50_95"])
    df.to_csv(out_dir / "accuracy_conditions.csv", index=False)
    print(df.groupby(["model", "condition"]).mean(numeric_only=True).round(3))
    print(df[df["class"].isin(["helmet", "no-helmet"])].round(3).to_string(index=False))


evaluate()
