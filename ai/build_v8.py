"""
build_v8.py  3차 학습 데이터 (v7 + 학습 영상의 안 쓴 프레임 160장 + 부정 사진 보강)

입력: train_instruct_v7_png.json (2차 데이터, 그대로 둠)
      vqa_labels_v8_extra.csv     (새로 넣는 산불 사진 160장: 이미지·YOLO 라벨·연기 색·농도, AI 보조 육안 판정)
출력: train_instruct_v8_png.json (새 파일)
      datasets/wildfire_flip/      (좌우 반전한 '연기 없음' 사진, 새 폴더)

추가 내용
  1) 새 산불 사진 160장: [refer] 박스 정답(YOLO 라벨 -> 0~100 정수, 1차와 같은 변환) + VQA 색·농도 (옅은 연기 농도 질문 3번)
     평가셋 영상과 겹치지 않는 학습 영상에서만 고름 (옅은 연기가 많은 heinola 영상 우선)
  2) 연기 없음 사진: 아직 안 쓴 사진(평가 영상 제외) + 기존 연기 없음 사진 100장을 좌우 반전 -> 긍정·부정 비율 유지
실행: python build_v8.py
"""
import csv, json, os, random
from collections import Counter
from PIL import Image, ImageOps

SRC, LABELS, OUT = "train_instruct_v7_png.json", "vqa_labels_v8_extra.csv", "train_instruct_v8_png.json"
FLIP_DIR = "datasets/wildfire_flip"
Q_REFER = "<image>\n[refer] where is <p>wildfire</p> ?"
NO_FIRE = "There is no wildfire in this image."
Q_COLOR = "<image>\n[vqa] What color is the smoke?"
Q_DENSITY = "<image>\n[vqa] Is the smoke thick or thin?"
THIN_REPEAT, N_FLIP = 3, 100

data = json.load(open(SRC, encoding="utf-8"))
used = {os.path.basename(x["image"].replace("\\", "/")) for x in data}
add = []

def boxes(label):
    out = ""
    for line in open(label, encoding="utf-8", errors="ignore"):
        t = line.split()
        if len(t) >= 5:
            cx, cy, w, h = map(float, t[1:5])
            x0, y0, x1, y1 = (round(v * 100) for v in (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
            out += f"{{<{x0}><{y0}><{x1}><{y1}>|<0>}}"
    return out

for r in csv.DictReader(open(LABELS, encoding="utf-8-sig")):
    b = boxes(r["label"])
    assert b, r["id"]
    add.append({"id": f"train_wildfire_pos_v8_{r['id']}", "image": r["image"],
                "conversations": [{"from": "human", "value": Q_REFER}, {"from": "gpt", "value": b}]})
    add.append({"id": f"vqa_color_{r['id']}", "image": r["image"],
                "conversations": [{"from": "human", "value": Q_COLOR}, {"from": "gpt", "value": r["color"]}]})
    for k in range(THIN_REPEAT if r["density"] == "thin" else 1):
        add.append({"id": f"vqa_density_{r['id']}_{k}", "image": r["image"],
                    "conversations": [{"from": "human", "value": Q_DENSITY}, {"from": "gpt", "value": r["density"]}]})

neg = [x for x in data if x["id"].startswith("train_wildfire_neg_")]
empty_dir = os.path.dirname(neg[0]["image"].replace("\\", "/"))
eval_names = {r["path"].replace("\\", "/").split("/")[-1] for r in csv.DictReader(open("eval_set_200.csv", encoding="utf-8-sig"))}
eval_videos = {n.split("_frame")[0] for n in eval_names if "_frame" in n}  # 평가 영상(재난·대조)은 프레임 하나도 쓰지 않음
for n in sorted(os.listdir(empty_dir)):
    if n not in used and n not in eval_names and n.split("_frame")[0] not in eval_videos:
        add.append({"id": f"train_wildfire_neg_v8_{n[:-4]}", "image": (empty_dir + "/" + n).replace("/", "\\"),
                    "conversations": [{"from": "human", "value": Q_REFER}, {"from": "gpt", "value": NO_FIRE}]})

os.makedirs(FLIP_DIR, exist_ok=True)
for x in random.Random(0).sample(neg, N_FLIP):
    src = x["image"].replace("\\", "/")
    dst = f"{FLIP_DIR}/{os.path.basename(src)[:-4]}_flip.jpg"
    if not os.path.exists(dst):
        ImageOps.mirror(Image.open(src).convert("RGB")).save(dst, quality=95)
    add.append({"id": x["id"] + "_flip", "image": dst.replace("/", "\\"),
                "conversations": [{"from": "human", "value": Q_REFER}, {"from": "gpt", "value": NO_FIRE}]})

out = data + add
random.Random(1).shuffle(out)
json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
kind = lambda x: ("vqa" if x["id"].startswith("vqa") else
                  ("pos" if "{<" in x["conversations"][1]["value"] else "neg")) + ("_landslide" if "landslide" in x["image"] else "")
print(f"v7 {len(data)}개 -> v8 {len(out)}개 (추가 {len(add)}개)")
print("v7:", dict(Counter(map(kind, data))))
print("v8:", dict(Counter(map(kind, out))))
