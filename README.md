# Helmet Detection: YOLO26n vs YOLO26s (CPE-202)

## ติดตั้ง
    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt

## ชุดข้อมูล
Roboflow `helmet-detection-ntbfz-vk1bb` version 1 (CC BY 4.0)
https://app.roboflow.com/-v6ifg/helmet-detection-ntbfz-vk1bb/1
ดาวน์โหลดแบบ YOLO format วางในโฟลเดอร์ `data/`
คลาส: bicyclist, driver, helmet, no-helmet

## รันซ้ำ
    python split_data.py
    python evaluate.py
    python benchmark.py test.mp4
    python plot.py
    python plot_conditions.py
    python demo.py test.mp4
    python save_video.py test.mp4

`weights/` มีโมเดลที่เทรนแล้ว ถ้าต้องการเทรนใหม่ใช้ `python train.py`
การเทรนจริงทำบน Google Colab (Tesla T4) ดู notebook ในโฟลเดอร์ `notebooks/`
ค่าในสคริปต์กราฟกรอกจากผลการทดลอง หากรันใหม่ต้องแก้ค่าตาม

## ผลบน test set (mAP@50 เฉลี่ย 4 คลาส)
| โมเดล | ปกติ | แสงน้อย (จำลอง) | ถูกบดบัง (จำลอง) | FPS |
|---|---|---|---|---|
| YOLO26n | 0.922 | 0.868 | 0.783 | 16.26 |
| YOLO26s | 0.938 | 0.896 | 0.802 | 8.09 |

## สเปกเครื่องวัดความเร็ว
CPU / GPU / RAM: (กรอก)

## หน้าที่สมาชิก
- (ชื่อ): (หน้าที่ที่ทำจริง)
- (ชื่อ): (หน้าที่ที่ทำจริง)
