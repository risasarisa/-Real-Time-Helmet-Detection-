"""สาธิตสด: python demo.py (เว็บแคม) หรือ python demo.py test.mp4  กด q เพื่อออก"""
import sys
import time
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


model = YOLO("weights/yolo26n.pt")
cap = cv2.VideoCapture(sys.argv[1] if len(sys.argv) > 1 else 0)
cv2.namedWindow("Helmet PoC", cv2.WINDOW_NORMAL)
while True:
    start = time.perf_counter()
    ok, frame = cap.read()
    if not ok:
        break
    result = model.predict(frame, imgsz=640, conf=0.25, verbose=False)[0]
    view = draw(frame, result)
    fps = 1 / (time.perf_counter() - start)
    cv2.putText(view, f"FPS {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Helmet PoC", view)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()
