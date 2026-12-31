"""วัดความเร็วบนวิดีโอ 3 รอบ: python benchmark.py test.mp4 normal"""
import csv
import statistics
import sys
import time
from pathlib import Path
import cv2
from ultralytics import YOLO

video = sys.argv[1]
condition = sys.argv[2] if len(sys.argv) > 2 else "default"
out = Path("speed.csv")
new = not out.exists()

rows = []
for name in ["yolo26n", "yolo26s"]:
    weights_path = Path(f"weights/{name}.pt")
    model = YOLO(str(weights_path) if weights_path.exists() else f"{name}.pt")
    fps_runs, lat_runs = [], []
    for _ in range(3):
        cap = cv2.VideoCapture(video)
        times = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.perf_counter()
            model.predict(frame, imgsz=640, conf=0.25, verbose=False)
            times.append((time.perf_counter() - t0) * 1000.0)
        cap.release()
        times = times[10:]
        if not times:
            sys.exit("อ่านวิดีโอไม่ได้ หรือวิดีโอสั้นเกินไป (<11 เฟรม)")
        mean_lat = statistics.mean(times)
        lat_runs.append(mean_lat)
        fps_runs.append(1000.0 / mean_lat)

    rows.append([
        name,
        condition,
        Path(video).name,
        round(statistics.mean(fps_runs), 2),
        round(statistics.stdev(fps_runs), 2) if len(fps_runs) > 1 else 0.0,
        round(statistics.mean(lat_runs), 2),
    ])

with out.open("a", newline="") as f:
    w = csv.writer(f)
    if new:
        w.writerow(["model", "condition", "video", "fps_mean", "fps_std", "latency_mean_ms"])
    w.writerows(rows)
print(rows)
