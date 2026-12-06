import csv
import random
import re
from pathlib import Path
import h5py
import numpy as np

random.seed(42)

WF = Path("datasets/wildfire/1dce1023-493a-4d63-a906-f2a44f831898_uq1hxkxq/Boreal-Forest-Fire/Boreal-Forest-Fire-Subset-A")
LS = Path("datasets/landslide/archive/TrainData")

rows = []

# ---------- 산불: 영상(DJI 번호) 단위로 그룹 ----------
def video_id(path):
    stem = path.stem  # "evoDJI_0001_frame109" 또는 "heinola_DJI_0048_frame217"
    idx = stem.find("DJI_")
    region = stem[:idx].rstrip("_")
    rest = stem[idx + 4:]          # "0001_frame109" 또는 "0048_frame217"
    vidnum = rest.split("_")[0]
    return (region, vidnum)

wf_with, wf_without = {}, {}
for region_dir in WF.glob("*-Images"):
    label_dir = WF / region_dir.name.replace("-Images", "-Labels")
    for img in region_dir.glob("*.jpg"):
        lbl = label_dir / (img.stem + ".txt")
        vid = video_id(img)
        has_smoke = lbl.exists() and lbl.stat().st_size > 0
        bucket = wf_with if has_smoke else wf_without
        bucket.setdefault(vid, []).append(img)

def frame_num(p):
    m = re.search(r"frame(\d+)", p.stem)
    return int(m.group(1)) if m else 0

def pick_diverse(bucket, n, min_gap=30):
    for v in bucket:
        bucket[v].sort(key=frame_num)
    vids = list(bucket.keys())

    picked = []
    chosen_by_vid = {}
    random.shuffle(vids)
    for v in vids:
        if len(picked) >= n:
            break
        p = random.choice(bucket[v])
        picked.append(p)
        chosen_by_vid.setdefault(v, []).append(frame_num(p))

    gap = min_gap
    while len(picked) < n and gap >= 1:
        improved = False
        random.shuffle(vids)
        for v in vids:
            if len(picked) >= n:
                break
            used = chosen_by_vid.get(v, [])
            candidates = [p for p in bucket[v] if all(abs(frame_num(p) - f) >= gap for f in used)]
            if candidates:
                p = random.choice(candidates)
                picked.append(p)
                chosen_by_vid.setdefault(v, []).append(frame_num(p))
                improved = True
        if not improved:
            gap = gap // 2  # 더 못 채우면 간격 조건을 절반으로 완화

    print(f"  -> 사용된 영상 수: {len(chosen_by_vid)}개, 뽑힌 이미지 수: {len(picked)}장, 최종 간격 조건: {gap}")
    return picked[:n]

    # 2단계: 부족하면 같은 영상에서 프레임 번호가 min_gap 이상 떨어진 걸 추가
    improved = True
    while len(picked) < n and improved:
        improved = False
        random.shuffle(vids)
        for v in vids:
            if len(picked) >= n:
                break
            used = chosen_by_vid.get(v, [])
            candidates = [p for p in bucket[v] if all(abs(frame_num(p) - f) >= min_gap for f in used)]
            if candidates:
                p = random.choice(candidates)
                picked.append(p)
                chosen_by_vid.setdefault(v, []).append(frame_num(p))
                improved = True

    print(f"  -> 사용된 영상 수: {len(chosen_by_vid)}개, 뽑힌 이미지 수: {len(picked)}장")
    return picked[:n]

wf_disaster = pick_diverse(wf_with, 50)
wf_control = pick_diverse(wf_without, 50)

print(f"산불: 재난 {len(wf_disaster)}장 (서로 다른 영상 {len(set(video_id(p) for p in wf_disaster))}개), "
      f"대조 {len(wf_control)}장")

for p in wf_disaster:
    rows.append([f"wildfire_{p.stem}", str(p), "wildfire", "disaster", "yes", "Boreal Forest Fire"])
for p in wf_control:
    rows.append([f"wildfire_{p.stem}", str(p), "wildfire", "control", "no", "Boreal Forest Fire"])

# ---------- 산사태: 마스크 픽셀 수로 분류 ----------
ls_with, ls_without = [], []
for i in range(1, 3800):
    mp = LS / "mask" / f"mask_{i}.h5"
    if not mp.exists():
        continue
    with h5py.File(mp, "r") as f:
        pix = int(f["mask"][:].sum())
    if pix > 50:
        ls_with.append(i)
    elif pix == 0:
        ls_without.append(i)

random.shuffle(ls_with)
random.shuffle(ls_without)
ls_disaster = ls_with[:50]
ls_control = ls_without[:50]
print(f"산사태: 재난 {len(ls_disaster)}장, 대조 {len(ls_control)}장 "
      f"(전체 후보: 재난 {len(ls_with)}, 대조 {len(ls_without)})")

for i in ls_disaster:
    rows.append([f"landslide_{i}", f"img/image_{i}.h5", "landslide", "disaster", "yes", "Landslide4Sense"])
for i in ls_control:
    rows.append([f"landslide_{i}", f"img/image_{i}.h5", "landslide", "control", "no", "Landslide4Sense"])

# ---------- 저장 ----------
with open("eval_set_200.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["id", "path", "disaster_type", "group", "ground_truth", "source"])
    w.writerows(rows)

print(f"\n총 {len(rows)}장 -> eval_set_200.csv 저장 완료")