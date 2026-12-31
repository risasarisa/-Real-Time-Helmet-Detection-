"""บันทึกวิดีโอผลตรวจจับ: python save_video.py test.mp4"""
import sys
import cv2
from ultralytics import YOLO

COLORS = {  # BGR
    "helmet": (0, 200, 0),
    "no-helmet": (0, 0, 255),
    "driver": (230, 200, 0),
    "bicyclist": (0, 165, 255),
}


def draw(frame, result):
    height, width = frame.shape[:2]
    scale = max(width / 1920 * 0.7, 0.4)
    for box in result.boxes:
        name = result.names[int(box.cls[0])]
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        color = COLORS.get(name, (255, 255, 255))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        text = f"{name} {float(box.conf[0]):.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        h = th + 8
        if name in ("driver", "bicyclist"):
            top = min(y2, height - h)  # ป้ายคนขับอยู่ใต้กรอบ
        else:
            top = max(y1 - h, 0)       # ป้ายหมวกอยู่เหนือกรอบ
        left = max(min(x1, width - tw - 6), 0)
        cv2.rectangle(frame, (left, top), (left + tw + 6, top + h), color, -1)
        cv2.putText(frame, text, (left + 3, top + th + 3),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA)
    return frame


video = sys.argv[1]
for name in ["yolo26n", "yolo26s"]:
    model = YOLO(f"weights/{name}.pt")
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    out = cv2.VideoWriter(f"result_{name}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        result = model.predict(frame, imgsz=640, conf=0.25, verbose=False)[0]
        out.write(draw(frame, result))
    cap.release()
    out.release()
    print(f"บันทึกแล้ว: result_{name}.mp4")
