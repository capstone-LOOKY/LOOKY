"""
bench_v8.py  11주차 벤치마크: 서비스 코드(infer_api.py) 그대로 평가셋 200장을 한 장씩 처리

1) 프레임당 처리시간 분포(평균·중앙값·최대)를 산불/산사태, 재난/대조로 나눠 정리
   - 엔진 시간: infer_api 의 engine.infer() 시간 (산사태는 박스 이어쓰기(force_box) 포함)
   - 전체 시간: 이미지 열기·정사각형 변환까지 포함한 시간
2) 탐지된 산불 프레임에는 VQA 2개(연기 색·농도)를 이어서 묻고, 탐지+VQA 합계 시간을 냄
3) VQA 답의 확신도(첫 단어 확률)를 저장 -> 확실한 답만 해설에 쓸 기준을 정하는 데 사용
   확신도 = 두 선택지 확률을 합 1로 맞췄을 때 고른 답의 확률 (0.5 = 반반, 1.0 = 확실)

결과: /mnt/c/Users/amorj/GeoChat/bench_v8.csv (프레임별), 화면에 요약
실행 (컨테이너, -w /home/amorj/GeoChat):
  python /mnt/c/Users/amorj/GeoChat/bench_v8.py --model /home/amorj/geochat-llava-awq-w4a16-v8
"""
import argparse
import csv
import math
import os
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from infer_api import GeoChatEngine, _build_ids, _expand2square  # noqa: E402

WIN = "/mnt/c/Users/amorj/GeoChat"
EVAL_CSV = "eval_set_200_linux.csv"           # -w /home/amorj/GeoChat 기준
LABELS = os.path.join(WIN, "vqa_labels_eval.csv")
OUT_CSV = os.path.join(WIN, "bench_v8.csv")
THRESHOLDS = {"wildfire": 0.0, "landslide": 0.73}  # v8 기준값 (infer_api 교체 여부와 상관없이 고정)
VQA = [
    ("color", "[vqa] What color is the smoke?", {"white": "white", "gray": "gray", "grey": "gray"}),
    ("density", "[vqa] Is the smoke thick or thin?", {"thick": "thick", "thin": "thin"}),
]


def load_image(row):
    if row["disaster_type"] == "wildfire":
        return Image.open(row["path"]).convert("RGB")
    import h5py
    import numpy as np
    with h5py.File(Path("datasets/landslide/archive/TrainData") / row["path"], "r") as f:
        img = f["img"][:]
    rgb = img[:, :, [3, 2, 1]]
    lo, hi = np.percentile(rgb, [2, 98])
    rgb = np.clip((rgb - lo) / (hi - lo), 0, 1)
    return Image.fromarray((rgb * 255).astype(np.uint8)).resize((512, 512), Image.NEAREST)


def answer_probs(first_logprobs, words):
    """첫 단어 후보 20개에서 선택지 단어의 확률을 모음 (없으면 0)"""
    p = {v: 0.0 for v in set(words.values())}
    for lp in first_logprobs.values():
        w = (lp.decoded_token or "").strip().lower()
        if w in words:
            p[words[w]] += math.exp(lp.logprob)
    return p


def stats(xs):
    if not xs:
        return "-"
    return f"평균 {statistics.mean(xs):,.0f} / 중앙값 {statistics.median(xs):,.0f} / 최대 {max(xs):,.0f} ms (n={len(xs)})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    from vllm import SamplingParams

    rows = list(csv.DictReader(open(EVAL_CSV, encoding="utf-8-sig")))
    labels = {r["eval_id"]: r for r in csv.DictReader(open(LABELS, encoding="utf-8-sig"))}

    t_load = time.perf_counter()
    engine = GeoChatEngine(args.model, thresholds=THRESHOLDS)
    print(f"[load] 모델 준비 {time.perf_counter() - t_load:.1f}s, 기준값 {engine.thresholds}", flush=True)
    sp_vqa = SamplingParams(temperature=0.0, max_tokens=8, logprobs=20)
    vqa_ids = [(name, _build_ids(engine.tok, q), words) for name, q, words in VQA]

    # 첫 요청(콜드 스타트)은 따로 재고 통계에서 뺌
    t0 = time.perf_counter()
    engine.infer(load_image(rows[0]), rows[0]["disaster_type"], "warmup")
    print(f"[cold] 첫 요청 {time.perf_counter() - t0:.1f}s (통계 제외)", flush=True)

    out = []
    for i, r in enumerate(rows, 1):
        t_all = time.perf_counter()
        img = load_image(r)
        res = engine.infer(img, r["disaster_type"], r["id"])
        row = {"id": r["id"], "disaster_type": r["disaster_type"], "group": r["group"],
               "detected": int(res["detected"]), "n_boxes": len(res["boxes"]),
               "engine_ms": engine.last_elapsed_ms, "total_ms": None, "vqa_ms": None,
               "color": "", "color_conf": "", "color_answer": "", "density": "", "density_conf": "", "density_answer": ""}
        if res["detected"] and r["disaster_type"] == "wildfire":
            sq = _expand2square(img, engine.bg)
            reqs = [{"prompt_token_ids": ids, "multi_modal_data": {"image": sq}} for _, ids, _ in vqa_ids]
            t_v = time.perf_counter()
            with engine.lock:
                outs = engine.llm.generate(reqs, sp_vqa, use_tqdm=False)
            row["vqa_ms"] = round((time.perf_counter() - t_v) * 1000)
            for (name, _, words), o in zip(vqa_ids, outs):
                p = answer_probs(o.outputs[0].logprobs[0], words)
                tot = sum(p.values())
                best = max(p, key=p.get)
                row[name] = best if tot > 0 else "other"
                row[f"{name}_conf"] = round(p[best] / tot, 4) if tot > 0 else 0.0
                if r["id"] in labels:
                    row[f"{name}_answer"] = labels[r["id"]][name]
        row["total_ms"] = round((time.perf_counter() - t_all) * 1000)
        out.append(row)
        print(f"[{i}/{len(rows)}] {r['id']} det={row['detected']} engine={row['engine_ms']}ms "
              f"vqa={row['vqa_ms']}ms total={row['total_ms']}ms {row['color']}{row['color_conf']} {row['density']}{row['density_conf']}",
              flush=True)

    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)

    print("\n[처리시간] 엔진 = infer_api 추론, 전체 = 이미지 준비 포함 (VQA 제외)")
    for dt in ("wildfire", "landslide"):
        for g in ("disaster", "control"):
            sub = [x for x in out if x["disaster_type"] == dt and x["group"] == g]
            det = sum(x["detected"] for x in sub)
            print(f"  {dt:9s} {g:8s} 탐지 {det}/{len(sub)}")
            print(f"     엔진 {stats([x['engine_ms'] for x in sub])}")
            print(f"     전체 {stats([x['total_ms'] - (x['vqa_ms'] or 0) for x in sub])}")
    fire = [x for x in out if x["vqa_ms"] is not None]
    print(f"  VQA(질문 2개)      {stats([x['vqa_ms'] for x in fire])}")
    print(f"  탐지+VQA 합계      {stats([x['total_ms'] for x in fire])}")

    print("\n[VQA 확신도 기준별] 기준 이상인 답만 쓸 때: 쓰는 장수 / 그중 정답")
    for name in ("color", "density"):
        lab = [x for x in fire if x[f"{name}_answer"]]
        for t in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
            use = [x for x in lab if x[f"{name}_conf"] >= t]
            ok = sum(x[name] == x[f"{name}_answer"] for x in use)
            print(f"  {name:8s} 확신도>={t:.2f}: {len(use):2d}/{len(lab)}장 사용, 정답 {ok}/{len(use)}"
                  + (f" ({ok / len(use):.0%})" if use else ""))

    try:
        smi = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout.strip()
    except Exception as e:
        smi = str(e)
    print(f"\n[nvidia-smi] memory.used, memory.total (MiB): {smi}")
    print(f"[process max RSS] GiB: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f}")
    print("saved:", OUT_CSV)


if __name__ == "__main__":
    main()
