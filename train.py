"""เทรน Nano และ Small (ต้องใช้ GPU): python train.py  *จะเขียนทับ weights/*"""
import shutil
from pathlib import Path
from ultralytics import YOLO

Path("weights").mkdir(exist_ok=True)
for name in ["yolo26n", "yolo26s"]:
    model = YOLO(f"{name}.pt")
    model.train(data=str(Path("data/data_split.yaml").resolve()), epochs=50, imgsz=640,
                batch=16, seed=0, name=f"{name}_e50")
    shutil.copy(model.trainer.best, f"weights/{name}.pt")
