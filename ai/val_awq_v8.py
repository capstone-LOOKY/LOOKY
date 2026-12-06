"""
val_awq_v8.py  v8 양자화 모델(AWQ, vLLM)로 산사태 판정 기준값 다시 정하기

서비스는 첫 토큰 점수(log P('{') - log P('There'))가 기준값 이상이면 재난으로 판정합니다.
양자화 모델과 HF 모델은 점수 크기가 달라서, 기준값은 서비스와 같은 양자화 모델로 정해야 합니다.
검증셋: score_val.py 와 같은 산사태 사진 300장 (학습에 안 쓴 사진, 양성 150 / 음성 150, seed 0)
-> 검증셋으로 기준값을 고르고, 평가셋(eval_results_200_awq_v8_docker.csv)에는 적용 결과만 확인합니다.
결과: val_scores_awq_v8.csv

실행 (컨테이너, -w /mnt/c/Users/amorj/GeoChat):
  python val_awq_v8.py --model /home/amorj/geochat-llava-awq-w4a16-v8
"""
import argparse
import csv
import json
import os
import random
import sys

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from infer_api import GeoChatEngine, _build_ids, _expand2square, _first_token_score  # noqa: E402

OUT = "val_scores_awq_v8.csv"
EVAL_RESULT = "eval_results_200_awq_v8_docker.csv"


def build_val(n=150, seed=0):  # score_val.py 와 같은 방식, 같은 순서
    v2 = json.load(open("train_instruct_v2_png.json", encoding="utf-8"))
    v3ids = {x["id"] for x in json.load(open("train_instruct_v3_png.json", encoding="utf-8"))}
    val = [x for x in v2 if "landslide" in str(x.get("image", "")).lower() and x["id"] not in v3ids]
    pos = [x for x in val if x["conversations"][1]["value"].lstrip().startswith("{")]
    neg = [x for x in val if not x["conversations"][1]["value"].lstrip().startswith("{")]
    rnd = random.Random(seed)
    rnd.shuffle(pos)
    rnd.shuffle(neg)
    return pos[:n] + neg[:n]


def rates(pos, neg, t):
    return sum(s >= t for s in pos) / len(pos), sum(s >= t for s in neg) / len(neg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    from vllm import SamplingParams

    v8ids = {x["id"] for x in json.load(open("train_instruct_v8_png.json", encoding="utf-8"))}
    items = build_val()
    assert not any(it["id"] in v8ids for it in items), "검증 사진이 v8 학습 데이터에 있음"
    engine = GeoChatEngine(args.model)
    llm, tok, bg = engine.llm, engine.tok, engine.bg
    sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
    ids = _build_ids(tok, "[refer] where is <p>landslide</p> ?")

    rows = []
    for k in range(0, len(items), 8):
        chunk = items[k:k + 8]
        reqs = [{"prompt_token_ids": ids, "multi_modal_data": {"image": _expand2square(
            Image.open(it["image"].replace("\\", "/")).convert("RGB"), bg)}} for it in chunk]
        for it, o in zip(chunk, llm.generate(reqs, sp, use_tqdm=False)):
            gt = int(it["conversations"][1]["value"].lstrip().startswith("{"))
            rows.append({"id": it["id"], "gt": gt, "score": round(_first_token_score(o.outputs[0].logprobs[0]), 4)})
        print(f"[{len(rows)}/{len(items)}]", flush=True)
    with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["id", "gt", "score"])
        w.writeheader()
        w.writerows(rows)

    pos = [r["score"] for r in rows if r["gt"] == 1]
    neg = [r["score"] for r in rows if r["gt"] == 0]
    auc = sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / len(pos) / len(neg)
    print(f"\n[검증셋 AWQ v8] 양성 {len(pos)} / 음성 {len(neg)}  AUC {auc:.3f}  "
          f"평균 점수 양성 {sum(pos)/len(pos):.2f} 음성 {sum(neg)/len(neg):.2f}")
    cands = sorted(set(pos + neg))
    choices = {"best(recall-FPR)": max(cands, key=lambda t: rates(pos, neg, t)[0] - rates(pos, neg, t)[1])}
    for tgt in (0.05, 0.10, 0.20):
        ok = [t for t in cands if rates(pos, neg, t)[1] <= tgt]
        if ok:
            choices[f"FPR<={int(tgt*100)}%"] = min(ok)
    ev = [r for r in csv.DictReader(open(EVAL_RESULT, encoding="utf-8-sig")) if r["disaster_type"] == "landslide"]
    ep = [float(r["first_token_score"]) for r in ev if r["group"] == "disaster"]
    en = [float(r["first_token_score"]) for r in ev if r["group"] == "control"]
    print("기준값 후보 (검증셋으로 고름) -> 평가셋 적용 결과")
    for name, t in choices.items():
        vr, vf = rates(pos, neg, t)
        er, ef = rates(ep, en, t)
        print(f"  {name:17s} t={t:6.2f} | 검증 재현율 {vr:.0%} 오탐 {vf:.0%} | 평가 재난 {sum(s >= t for s in ep)}/{len(ep)} "
              f"대조 오탐 {sum(s >= t for s in en)}/{len(en)}")
    print("saved:", OUT)


if __name__ == "__main__":
    main()
