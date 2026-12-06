"""
eval_iou.py  (10주차 박스 정확도 평가)

9주차 컨테이너 평가 결과(eval_results_200_awq32_docker.csv)의 모델 박스를
데이터셋 정답 라벨(YOLO txt 또는 VOC xml)과 비교해 IoU를 계산합니다. 모델을 다시 돌리지 않습니다(CPU만 사용).

대상: 산불 재난 사진(group=disaster). 산사태 정답은 마스크(h5)라 이 스크립트에서는 제외.
박스: 합치기 전(모델 원문 그대로)과 합치기 후(infer_api.merge_boxes, 10주차 추가) 두 가지로 계산.

사진 한 장마다
  iou_best   : 정답 박스와 모델 박스 쌍 중 가장 큰 IoU (못 찾으면 0)
  iou_union  : 모델 박스 전체를 덮는 박스 vs 정답 박스 전체를 덮는 박스의 IoU (해설 문장이 쓰는 기준)
  center_hit : 모델 박스(전체 덮는 박스) 중심이 정답 박스 안에 있는가 = 위치는 맞혔는가
  area_ratio : 모델 박스 넓이 / 정답 박스 넓이 (1보다 작으면 작게 잡음)
탐지 판정은 서비스와 같게: 첫 단어 점수 >= 0 이고 박스가 있을 때. 미탐지 사진은 IoU 0, 위치 실패로 셈.

실행 (Ubuntu, ~/GeoChat 에서):
  cd ~/GeoChat && python3 /mnt/c/Users/amorj/GeoChat/eval_iou.py /mnt/c/Users/amorj/GeoChat/eval_results_200_awq32_docker.csv
결과: /mnt/c/Users/amorj/GeoChat/iou_results.csv (사진별), 화면에 요약
"""
import csv
import glob
import os
import re
import statistics
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from infer_api import merge_boxes, parse_geochat_output  # 서비스와 같은 파싱·합치기 함수

THRESHOLD = 0.0
OUT = "/mnt/c/Users/amorj/GeoChat/iou_results.csv"
WILDFIRE_ROOT = "datasets/wildfire"


# ---------------------------------------------------------------- 정답 라벨 찾기·읽기
def build_label_index(root):
    """파일 이름(확장자 제외) -> 라벨 파일 경로 목록 (txt, xml)"""
    index = {}
    for ext in ("txt", "xml"):
        for p in glob.glob(os.path.join(root, "**", f"*.{ext}"), recursive=True):
            index.setdefault(Path(p).stem, []).append(p)
    return index


def _common_prefix_len(a, b):
    n = 0
    for x, y in zip(Path(a).parts, Path(b).parts):
        if x != y:
            break
        n += 1
    return n


def find_label(img_path, index):
    """사진과 같은 이름의 라벨 중, 사진과 폴더 경로가 가장 많이 겹치는 것 (같은 subset 우선)"""
    cands = index.get(Path(img_path).stem, [])
    if not cands:
        return None
    return max(cands, key=lambda c: _common_prefix_len(c, img_path))


def read_label(path):
    """정답 박스 목록 (0~100 비율 좌표). 빈 파일이면 빈 목록"""
    boxes = []
    if path.endswith(".txt"):
        for line in open(path, encoding="utf-8", errors="ignore"):
            parts = line.split()
            if len(parts) < 5:
                continue
            cls, cx, cy, w, h = parts[0], *map(float, parts[1:5])
            boxes.append({"cls": cls, "x0": (cx - w / 2) * 100, "y0": (cy - h / 2) * 100,
                          "x1": (cx + w / 2) * 100, "y1": (cy + h / 2) * 100})
    else:
        root = ET.parse(path).getroot()
        W = float(root.findtext("size/width") or 0)
        H = float(root.findtext("size/height") or 0)
        if W and H:
            for obj in root.findall("object"):
                bb = obj.find("bndbox")
                if bb is None:
                    continue
                boxes.append({"cls": obj.findtext("name") or "",
                              "x0": float(bb.findtext("xmin")) / W * 100, "y0": float(bb.findtext("ymin")) / H * 100,
                              "x1": float(bb.findtext("xmax")) / W * 100, "y1": float(bb.findtext("ymax")) / H * 100})
    return boxes


# ---------------------------------------------------------------- 계산
def clip_box(b):
    return {k: max(0.0, min(100.0, float(b[k]))) for k in ("x0", "y0", "x1", "y1")}


def area(b):
    return max(0.0, b["x1"] - b["x0"]) * max(0.0, b["y1"] - b["y0"])


def iou(a, b):
    ix = max(0.0, min(a["x1"], b["x1"]) - max(a["x0"], b["x0"]))
    iy = max(0.0, min(a["y1"], b["y1"]) - max(a["y0"], b["y0"]))
    inter = ix * iy
    u = area(a) + area(b) - inter
    return inter / u if u > 0 else 0.0


def union_box(boxes):
    return {"x0": min(b["x0"] for b in boxes), "y0": min(b["y0"] for b in boxes),
            "x1": max(b["x1"] for b in boxes), "y1": max(b["y1"] for b in boxes)}


def score_image(pred, gt):
    if not pred:
        return {"iou_best": 0.0, "iou_union": 0.0, "center_hit": 0, "area_ratio": None}
    pred = [clip_box(b) for b in pred]
    gt = [clip_box(b) for b in gt]
    pu, gu = union_box(pred), union_box(gt)
    cx, cy = (pu["x0"] + pu["x1"]) / 2, (pu["y0"] + pu["y1"]) / 2
    hit = int(any(g["x0"] <= cx <= g["x1"] and g["y0"] <= cy <= g["y1"] for g in gt))
    return {"iou_best": max(iou(p, g) for p in pred for g in gt),
            "iou_union": iou(pu, gu),
            "center_hit": hit,
            "area_ratio": area(pu) / area(gu) if area(gu) > 0 else None}


def summarize(rows, key_prefix):
    n = len(rows)
    ib = [r[f"{key_prefix}iou_best"] for r in rows]
    iu = [r[f"{key_prefix}iou_union"] for r in rows]
    hit = sum(r[f"{key_prefix}center_hit"] for r in rows)
    ar = [r[f"{key_prefix}area_ratio"] for r in rows if r[f"{key_prefix}area_ratio"] is not None]
    nb = [r[f"{key_prefix}n_boxes"] for r in rows]
    print(f"  평균 IoU(가장 잘 맞는 쌍) {statistics.mean(ib):.3f}  /  중앙값 {statistics.median(ib):.3f}")
    print(f"  평균 IoU(전체 덮는 박스)  {statistics.mean(iu):.3f}  /  중앙값 {statistics.median(iu):.3f}")
    for t in (0.5, 0.3):
        print(f"  IoU {t} 이상: {sum(1 for v in ib if v >= t)}/{n}장 ({sum(1 for v in ib if v >= t) / n:.0%})")
    print(f"  위치 맞힘(모델 박스 중심이 정답 안): {hit}/{n}장 ({hit / n:.0%})")
    if ar:
        print(f"  넓이 비율(모델/정답) 중앙값 {statistics.median(ar):.2f}  "
              f"(0.5 미만 {sum(1 for v in ar if v < 0.5)}장, 2 초과 {sum(1 for v in ar if v > 2)}장 / 탐지 {len(ar)}장)")
    print(f"  사진당 박스 수 평균 {statistics.mean(nb):.2f}, 최대 {max(nb)}")


def main():
    if len(sys.argv) < 2:
        sys.exit("사용법: python3 eval_iou.py <eval_results csv>")
    rows_in = [r for r in csv.DictReader(open(sys.argv[1], encoding="utf-8-sig"))
               if r["disaster_type"] == "wildfire" and r["group"] == "disaster"]
    print(f"[대상] 산불 재난 사진 {len(rows_in)}장")
    index = build_label_index(WILDFIRE_ROOT)
    print(f"[라벨] 라벨 파일 {sum(len(v) for v in index.values())}개 찾음")

    rows, no_label, empty_label, classes = [], [], [], {}
    for r in rows_in:
        lab = find_label(r["path"], index)
        if not lab:
            no_label.append(r["id"])
            continue
        gt = read_label(lab)
        if not gt:
            empty_label.append(r["id"])
            continue
        for g in gt:
            classes[g["cls"]] = classes.get(g["cls"], 0) + 1
        try:
            score = float(r["first_token_score"])
        except (TypeError, ValueError):
            score = float("-inf")
        raw = parse_geochat_output(r["text"]) if score >= THRESHOLD else []
        merged = merge_boxes(raw)
        out = {"id": r["id"], "label_file": lab, "n_gt": len(gt), "score": round(score, 3), "detected": int(bool(raw))}
        for prefix, pred in (("raw_", raw), ("merged_", merged)):
            s = score_image(pred, gt)
            out[f"{prefix}n_boxes"] = len(pred)
            for k, v in s.items():
                out[f"{prefix}{k}"] = round(v, 4) if isinstance(v, float) else v
        rows.append(out)

    print(f"[제외] 라벨 없음 {len(no_label)}장, 라벨이 비어 있음 {len(empty_label)}장")
    if no_label:
        print("       라벨 없음 예:", ", ".join(no_label[:5]))
    print(f"[라벨 클래스] {classes}")
    if not rows:
        sys.exit("비교할 사진이 없습니다. 라벨 폴더 구조를 확인해 주세요.")

    det = sum(r["detected"] for r in rows)
    print(f"\n[평가 {len(rows)}장]  탐지 {det}장 (미탐지 {len(rows) - det}장은 IoU 0으로 계산)")
    print("\n■ 합치기 전 (9주차 결과 그대로)")
    summarize(rows, "raw_")
    print("\n■ 합치기 후 (10주차 merge_boxes 적용)")
    summarize(rows, "merged_")

    with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\nsaved:", OUT)


if __name__ == "__main__":
    main()