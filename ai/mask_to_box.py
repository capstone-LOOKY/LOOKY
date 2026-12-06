import h5py
import numpy as np
from scipy import ndimage

with h5py.File("datasets/landslide/archive/TrainData/mask/mask_1.h5", "r") as f:
    mask = f["mask"][:]

labeled, num = ndimage.label(mask)
h, w = mask.shape
MIN_PIXELS = 4  # 이보다 작은 영역은 노이즈로 버림

valid_boxes = []
for i in range(1, num + 1):
    ys, xs = np.where(labeled == i)
    if len(xs) < MIN_PIXELS:
        continue
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
    valid_boxes.append((x0, y0, x1, y1))
    print(f"박스: x0={x0/w*100:.0f} y0={y0/h*100:.0f} x1={x1/w*100:.0f} y1={y1/h*100:.0f} (픽셀 {len(xs)}개)")

print(f"\n노이즈 제외 후 유효 영역 {len(valid_boxes)}개")