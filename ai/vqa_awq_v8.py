"""
vqa_awq_v8.py  v8 양자화 모델(AWQ 4bit, vLLM)로 연기 색·농도 VQA 평가

평가셋 산불 재난 사진 50장에 학습 때와 같은 질문 2개를 던지고 정답(vqa_labels_eval.csv)과 비교합니다.
질문 2개를 한 번에 처리한 시간도 잽니다 (서비스에서 탐지 후 추가로 드는 시간).
결과: /mnt/c/Users/amorj/GeoChat/vqa_results_awq_v8.csv

실행 (컨테이너, -w /home/amorj/GeoChat):
  python /mnt/c/Users/amorj/GeoChat/vqa_awq_v8.py --model /home/amorj/geochat-llava-awq-w4a16-v8
"""
import argparse
import csv
import os
import re
import statistics
import sys
import time
from collections import Counter

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from infer_api import GeoChatEngine, _build_ids, _expand2square  # noqa: E402

WIN = "/mnt/c/Users/amorj/GeoChat"
GEOCHAT_ROOT = "/home/amorj/GeoChat"
EVAL_CSV = os.path.join(GEOCHAT_ROOT, "eval_set_200_linux.csv")
LABELS = os.path.join(WIN, "vqa_labels_eval.csv")
OUT_CSV = os.path.join(WIN, "vqa_results_awq_v8.csv")
QUESTIONS = [
    ("color", "[vqa] What color is the smoke?", ["white", "gray"]),
    ("density", "[vqa] Is the smoke thick or thin?", ["thick", "thin"]),
]


def normalize(text, options):
    for w in re.findall(r"[a-z]+", text.lower()):
        w = "gray" if w == "grey" else w
        if w in options:
            return w
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    from vllm import SamplingParams

    paths = {r["id"]: r["path"] for r in csv.DictReader(open(EVAL_CSV, encoding="utf-8-sig"))}
    labels = list(csv.DictReader(open(LABELS, encoding="utf-8-sig")))
    engine = GeoChatEngine(args.model)
    llm, tok, bg = engine.llm, engine.tok, engine.bg
    sp = SamplingParams(temperature=0.0, max_tokens=8)
    q_ids = [(n, _build_ids(tok, q), o) for n, q, o in QUESTIONS]

    def ask(img):
        sq = _expand2square(img.convert("RGB"), bg)
        reqs = [{"prompt_token_ids": ids, "multi_modal_data": {"image": sq}} for _, ids, _ in q_ids]
        t0 = time.perf_counter()
        outs = llm.generate(reqs, sp, use_tqdm=False)
        return [o.outputs[0].text.strip() for o in outs], round((time.perf_counter() - t0) * 1000)

    ask(Image.open(os.path.join(GEOCHAT_ROOT, paths[labels[0]["eval_id"]])))  # 워밍업
    rows, times = [], []
    for i, lab in enumerate(labels, 1):
        img = Image.open(os.path.join(GEOCHAT_ROOT, paths[lab["eval_id"]]))
        ans, ms = ask(img)
        times.append(ms)
        row = {"id": lab["eval_id"], "ms_2q": ms}
        for (n, _, o), a in zip(q_ids, ans):
            row[f"{n}_raw"], row[n], row[f"{n}_answer"] = a, normalize(a, o), lab[n]
        rows.append(row)
        print(f"[{i}/{len(labels)}] {lab['eval_id']} 색 {row['color']}({lab['color']}) 농도 {row['density']}({lab['density']}) {ms}ms", flush=True)

    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n[VQA, AWQ v8] {len(rows)}장")
    for n, _, opts in QUESTIONS:
        print(f"  {n:8s} 정확도 {sum(r[n] == r[n + '_answer'] for r in rows)}/{len(rows)}  모델 답 {dict(Counter(r[n] for r in rows))}")
        for a in opts:
            sub = [r for r in rows if r[n + "_answer"] == a]
            print(f"     정답 {a:6s}: {sum(r[n] == a for r in sub)}/{len(sub)}")
    print(f"[시간] 질문 2개: 평균 {statistics.mean(times):.0f}ms, 중앙값 {statistics.median(times):.0f}ms, 최대 {max(times)}ms")
    print("saved:", OUT_CSV)


if __name__ == "__main__":
    main()
