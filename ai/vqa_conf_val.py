"""
vqa_conf_val.py  VQA 확신도 기준값 정하기 (검증셋)

v8 4bit 모델로 VQA 검증셋 47장(학습 영상의 안 쓴 프레임, 평가 영상 제외, AI 보조 육안 판정 정답)에
서비스와 같은 순서(탐지 -> VQA)로 질문하고, 답의 확신도별 정확도를 봅니다.
확신도 = 두 선택지 확률을 합 1로 맞췄을 때 고른 답의 확률 (0.5 = 반반, 1.0 = 확실)
기준값 = 검증셋에서 정확도 95% 이상이 되는 가장 낮은 확신도 -> 평가셋(bench_v8.csv)에는 적용 결과만 확인

결과: vqa_conf_val.csv
실행 (컨테이너, -w /mnt/c/Users/amorj/GeoChat):
  python vqa_conf_val.py --model /home/amorj/geochat-llava-awq-w4a16-v8
"""
import argparse
import csv
import os
import sys

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from infer_api import GeoChatEngine, _build_ids, _expand2square  # noqa: E402
from bench_v8 import VQA, THRESHOLDS, answer_probs  # noqa: E402

LABELS = "vqa_labels_val.csv"
EVAL_BENCH = "bench_v8.csv"
OUT = "vqa_conf_val.csv"
TARGET = 0.95
STEPS = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]


def table(rows, name, t):
    lab = [r for r in rows if r.get(f"{name}_answer")]
    use = [r for r in lab if float(r[f"{name}_conf"]) >= t]
    ok = sum(r[name] == r[f"{name}_answer"] for r in use)
    return len(use), len(lab), ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    from vllm import SamplingParams

    labels = list(csv.DictReader(open(LABELS, encoding="utf-8-sig")))
    engine = GeoChatEngine(args.model, thresholds=THRESHOLDS)
    sp = SamplingParams(temperature=0.0, max_tokens=8, logprobs=20)
    vqa_ids = [(n, _build_ids(engine.tok, q), w) for n, q, w in VQA]

    rows = []
    for i, lab in enumerate(labels, 1):
        img = Image.open(lab["image"].replace("\\", "/")).convert("RGB")
        res = engine.infer(img, "wildfire", lab["id"])
        sq = _expand2square(img, engine.bg)
        with engine.lock:
            outs = engine.llm.generate([{"prompt_token_ids": ids, "multi_modal_data": {"image": sq}}
                                        for _, ids, _ in vqa_ids], sp, use_tqdm=False)
        row = {"id": lab["id"], "detected": int(res["detected"])}
        for (n, _, w), o in zip(vqa_ids, outs):
            p = answer_probs(o.outputs[0].logprobs[0], w)
            tot = sum(p.values())
            best = max(p, key=p.get)
            row[n] = best if tot > 0 else "other"
            row[f"{n}_conf"] = round(p[best] / tot, 4) if tot > 0 else 0.0
            row[f"{n}_answer"] = lab[n]
        rows.append(row)
        print(f"[{i}/{len(labels)}] {lab['id']} det={row['detected']} 색 {row['color']}({row['color_conf']}) 정답 {lab['color']} | "
              f"농도 {row['density']}({row['density_conf']}) 정답 {lab['density']}", flush=True)

    with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    ev = [r for r in csv.DictReader(open(EVAL_BENCH, encoding="utf-8-sig")) if r["vqa_ms"]]
    print(f"\n[검증셋 {len(rows)}장 -> 기준값 선택(정확도 {TARGET:.0%} 이상인 가장 낮은 확신도) -> 평가셋 적용]")
    for name in ("color", "density"):
        print(f"  {name}")
        chosen = None
        for t in STEPS:
            u, n, ok = table(rows, name, t)
            acc = ok / u if u else 0
            eu, en, eok = table(ev, name, t)
            mark = ""
            if chosen is None and u and acc >= TARGET:
                chosen, mark = t, "  <- 선택"
            print(f"    확신도>={t:.2f} | 검증 {u:2d}/{n}장 사용, 정답 {ok}/{u}" + (f" ({acc:.0%})" if u else "")
                  + f" | 평가 {eu:2d}/{en}장 사용, 정답 {eok}/{eu}" + (f" ({eok / eu:.0%})" if eu else "") + mark)
        print(f"    선택한 기준값: {chosen}")
    print("saved:", OUT)


if __name__ == "__main__":
    main()
