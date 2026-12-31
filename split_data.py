"""แบ่งครึ่ง valid เป็น test (ทำครั้งเดียว) และสร้าง data/data_split.yaml: python split_data.py"""
import random
import shutil
from pathlib import Path
import yaml

root = Path("data").resolve()
if not (root / "test").exists():
    imgs = sorted((root / "valid/images").glob("*.*"), key=lambda p: p.name)
    random.Random(0).shuffle(imgs)
    (root / "test/images").mkdir(parents=True)
    (root / "test/labels").mkdir()
    for img in imgs[:len(imgs) // 2]:
        label = root / "valid/labels" / f"{img.stem}.txt"
        shutil.move(img, root / "test/images" / img.name)
        if label.exists():
            shutil.move(label, root / "test/labels" / label.name)

cfg = yaml.safe_load((root / "data.yaml").read_text())
cfg.update(path=str(root), train="train/images", val="valid/images", test="test/images")
(root / "data_split.yaml").write_text(yaml.safe_dump(cfg))
for s in ["train", "valid", "test"]:
    print(s, len(list((root / s / "images").glob("*.*"))))
