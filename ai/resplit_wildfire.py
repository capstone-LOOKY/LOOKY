import collections
import copy
import csv
import json
import os
import random
import re

ROOT = r"datasets\wildfire"
TRAIN_IN = "train_instruct.json"
EVAL_IN = "eval_set_200.csv"
TRAIN_OUT = "train_instruct_v2.json"
EVAL_OUT = "eval_set_200_v2.csv"

SEED = 42
POS_KEEP_EVERY = 2          # 학습 재난 프레임을 클립별로 N장 중 1장만 사용 (1이면 전부 사용)
EVAL_POS_N = 50
EVAL_NEG_N = 50
EVAL_NEG_CLIPS = ["heinola_DJI_0048", "karkkila_DJI_0003"]
REGIONS = ["heinola", "karkkila", "ruokolahti"]
MIN_FRAMES = 40

CLIP_RE = re.compile(r"^(.*)_frame(\d+)\.jpg$")


def spread(items, n):
    """정렬된 목록에서 n개를 고르게 뽑는다."""
    items = sorted(items)
    if len(items) <= n:
        return items
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]


# 1) 폴더 스캔
pos = collections.defaultdict(list)   # clip -> [(frame, path)]  (라벨이 비어있지 않은 재난 프레임)
neg = collections.defaultdict(list)   # clip -> [(frame, path)]  (Empty-Images)
skipped = 0
for dp, dn, fn in os.walk(ROOT):
    name = os.path.basename(dp)
    if name == "Empty-Images":
        kind = "neg"
    elif name.endswith("-Images"):
        kind = "pos"
    else:
        continue
    for f in fn:
        m = CLIP_RE.match(f)
        if not m:
            skipped += 1
            continue
        clip, fr = m.group(1), int(m.group(2))
        path = os.path.join(dp, f)
        if kind == "pos":
            lab = os.path.join(os.path.dirname(dp), name.replace("-Images", "-Labels"), f[:-4] + ".txt")
            if os.path.exists(lab) and os.path.getsize(lab) > 0:
                pos[clip].append((fr, path))
        else:
            neg[clip].append((fr, path))

if skipped:
    print(f"[경고] 파일명 형식이 달라 건너뛴 파일 {skipped}개 (알려주세요)")

# 2) 평가 클립 선정
rng = random.Random(SEED)
neg_clip_names = set(neg)
eval_pos_clips = sorted(c for c in pos if c.startswith("evo"))
for r in REGIONS:
    cand = sorted(c for c in pos if c.startswith(r) and c not in neg_clip_names and len(pos[c]) >= MIN_FRAMES)
    eval_pos_clips += rng.sample(cand, 2)
eval_clips = set(eval_pos_clips) | set(EVAL_NEG_CLIPS)

base, rem = divmod(EVAL_POS_N, len(eval_pos_clips))
eval_pos = []
for i, clip in enumerate(eval_pos_clips):
    k = base + (1 if i < rem else 0)
    eval_pos += [(clip, fr, p) for fr, p in spread(pos[clip], k)]

neg_pool = [(c, fr, p) for c in EVAL_NEG_CLIPS for fr, p in neg[c]]
eval_neg = spread(neg_pool, EVAL_NEG_N)

# 3) 평가 csv (기존 형식 유지, 산사태 행은 그대로)
with open(EVAL_IN, encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))
fields = list(rows[0].keys())
land_rows = [r for r in rows if r["disaster_type"] == "landslide"]
w_pos_tpl = next(r for r in rows if r["disaster_type"] == "wildfire" and r["ground_truth"] == "yes")
w_neg_tpl = next(r for r in rows if r["disaster_type"] == "wildfire" and r["ground_truth"] != "yes")


def make_row(tpl, path):
    r = dict(tpl)
    r["id"] = "wildfire_" + os.path.splitext(os.path.basename(path))[0]
    r["path"] = path
    return r


new_rows = [make_row(w_pos_tpl, p) for c, fr, p in eval_pos]
new_rows += [make_row(w_neg_tpl, p) for c, fr, p in eval_neg]
new_rows += land_rows
with open(EVAL_OUT, "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(new_rows)

# 4) 학습 json
data = json.load(open(TRAIN_IN, encoding="utf-8"))
others = [x for x in data if "wildfire" not in x["id"]]
w_pos = [x for x in data if "wildfire_pos" in x["id"]]
w_neg = [x for x in data if "wildfire_neg" in x["id"]]


def clip_of_path(p):
    m = CLIP_RE.match(os.path.basename(p.replace("\\", "/")))
    return (m.group(1), int(m.group(2))) if m else (None, 0)


by_clip = collections.defaultdict(list)
for x in w_pos:
    clip, fr = clip_of_path(x["image"])
    if clip not in eval_clips:
        by_clip[clip].append((fr, x))
train_pos = []
for clip, lst in by_clip.items():
    lst.sort(key=lambda t: t[0])
    train_pos += [x for i, (fr, x) in enumerate(lst) if i % POS_KEEP_EVERY == 0]

existing_neg = {x["image"]: x for x in w_neg}
next_id = max(int(x["id"].rsplit("_", 1)[1]) for x in w_neg) + 1
neg_tpl = w_neg[0]
train_neg = []
for clip in sorted(neg):
    if clip in eval_clips:
        continue
    for fr, p in sorted(neg[clip]):
        if p in existing_neg:
            train_neg.append(existing_neg[p])
        else:
            item = copy.deepcopy(neg_tpl)
            item["id"] = f"train_wildfire_neg_{next_id}"
            item["image"] = p
            next_id += 1
            train_neg.append(item)

out = others + train_pos + train_neg
json.dump(out, open(TRAIN_OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

# 5) 검증 및 요약
train_clips = {clip_of_path(x["image"])[0] for x in train_pos + train_neg}
overlap = train_clips & eval_clips
assert not overlap, f"클립 겹침: {overlap}"
train_paths = {x["image"] for x in train_pos + train_neg}
eval_paths = {p for c, fr, p in eval_pos + eval_neg}
assert not (train_paths & eval_paths), "이미지 파일 겹침"

print("=== 평가셋 (산불) ===")
print("재난 클립:", ", ".join(eval_pos_clips))
print("대조 클립:", ", ".join(EVAL_NEG_CLIPS))
print(f"재난 {len(eval_pos)}장 / 대조 {len(eval_neg)}장 (+ 산사태 {len(land_rows)}행 그대로)")
print("=== 학습 (산불) ===")
print(f"재난 {len(train_pos)}장 / 대조 {len(train_neg)}장 (새로 만든 대조 항목 {next_id - 1 - max(int(x['id'].rsplit('_', 1)[1]) for x in w_neg)}개)")
print(f"산사태 {len(others)}개 그대로 -> 학습 총 {len(out)}개")
print("학습-평가 클립 겹침: 0 / 이미지 겹침: 0 (검증 통과)")
print(f"저장: {TRAIN_OUT}, {EVAL_OUT}")