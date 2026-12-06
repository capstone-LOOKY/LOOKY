import json
import os

import h5py
import numpy as np
from PIL import Image

TRAIN_IN = "train_instruct_v2.json"
TRAIN_OUT = "train_instruct_v2_png.json"
OUT_DIR = r"datasets\landslide_rgb"

_printed = False


def h5_to_rgb_png(src, dst):
    global _printed
    with h5py.File(src, "r") as f:
        key = "img" if "img" in f else list(f.keys())[0]
        arr = f[key][()]
    if not _printed:
        print(f"[확인] h5 키: {key}, 배열 모양: {arr.shape}, 자료형: {arr.dtype}")
        _printed = True
    rgb = arr[:, :, [3, 2, 1]].astype(np.float32)  # B4, B3, B2
    lo, hi = np.percentile(rgb, [2, 98])
    rgb = np.clip((rgb - lo) / (hi - lo if hi > lo else 1.0), 0, 1)
    out = (rgb * 255).astype(np.uint8)
    Image.fromarray(out).resize((512, 512), Image.NEAREST).save(dst)


data = json.load(open(TRAIN_IN, encoding="utf-8"))
os.makedirs(OUT_DIR, exist_ok=True)

converted = 0
for item in data:
    img = item["image"]
    if img.lower().endswith(".h5"):
        name = os.path.splitext(os.path.basename(img.replace("\\", "/")))[0] + ".png"
        dst = os.path.join(OUT_DIR, name)
        h5_to_rgb_png(img, dst)
        item["image"] = dst
        converted += 1

json.dump(data, open(TRAIN_OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

missing = [it["image"] for it in data if not os.path.exists(it["image"])]
print(f"전체 {len(data)}개 중 산사태 {converted}개를 PNG로 변환했습니다.")
print(f"이미지 경로가 존재하지 않는 항목: {len(missing)}개")
for m in missing[:5]:
    print("  없음:", m)
print(f"저장: {TRAIN_OUT} (PNG는 {OUT_DIR} 폴더)")