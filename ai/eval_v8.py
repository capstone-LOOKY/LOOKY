"""
eval_v8.py  3차 어댑터(geochat-lora-v8) 평가: 박스 + 연기 속성 VQA를 한 번에

1) 박스: 평가셋 200장에 [refer] 질문 -> eval_results_200_refer_v8.csv (1차 eval_results_200_refer_ft.csv 와 같은 형식)
2) VQA : 산불 재난 사진 50장에 색·농도 질문 -> vqa_results_v8.csv, 정답(vqa_labels_eval.csv)과 비교한 정확도 출력
중간에 멈춰도 다시 실행하면 이어서 합니다.

실행 (아나콘다 프롬프트, geochat 환경):
  cd /d C:\\Users\\amorj\\GeoChat && python eval_v8.py
"""
import csv
import re
import time
from collections import Counter
from pathlib import Path

import torch

from geochat.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from geochat.conversation import conv_templates, SeparatorStyle
from geochat.mm_utils import process_images, tokenizer_image_token, KeywordsStoppingCriteria
from run_eval_ft import load_model, load_disaster_image, parse_pred, ImgArgs, QUESTIONS

ADAPTER = "checkpoints/geochat-lora-v8"
EVAL_CSV = "eval_set_200.csv"
OUT_REFER = "eval_results_200_refer_v8.csv"
OUT_VQA = "vqa_results_v8.csv"
LABELS = "vqa_labels_eval.csv"
VQA_Q = {
    "color": ("[vqa] What color is the smoke?", ["white", "gray"]),
    "density": ("[vqa] Is the smoke thick or thin?", ["thick", "thin"]),
}
ALIASES = {"grey": "gray"}


def ask(tokenizer, model, image_processor, image, question, max_new):
    image_tensor = process_images([image], image_processor, ImgArgs())
    image_tensor = image_tensor.to(model.device, dtype=torch.float16)
    conv = conv_templates["llava_v1"].copy()
    conv.append_message(conv.roles[0], DEFAULT_IMAGE_TOKEN + "\n" + question)
    conv.append_message(conv.roles[1], None)
    input_ids = tokenizer_image_token(conv.get_prompt(), tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).cuda()
    stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
    stop = KeywordsStoppingCriteria([stop_str], tokenizer, input_ids)
    with torch.inference_mode():
        out = model.generate(input_ids, images=image_tensor, do_sample=False, max_new_tokens=max_new,
                             use_cache=True, stopping_criteria=[stop])
    return tokenizer.decode(out[0, input_ids.shape[1]:], skip_special_tokens=True).strip()


def normalize(text, options):
    for w in re.findall(r"[a-z]+", text.lower()):
        w = ALIASES.get(w, w)
        if w in options:
            return w
    return "other"


def done_ids(path):
    if not Path(path).exists():
        return set()
    return {r["id"] for r in csv.DictReader(open(path, encoding="utf-8-sig"))}


def main():
    tokenizer, model, image_processor = load_model(ADAPTER)
    rows = list(csv.DictReader(open(EVAL_CSV, encoding="utf-8-sig")))

    # 1) 박스
    done = done_ids(OUT_REFER)
    new = not Path(OUT_REFER).exists()
    with open(OUT_REFER, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["id", "disaster_type", "group", "ground_truth", "prediction", "raw_output", "elapsed_ms", "error"])
        for i, r in enumerate(rows, 1):
            if r["id"] in done:
                continue
            try:
                t0 = time.perf_counter()
                text = ask(tokenizer, model, image_processor, load_disaster_image(r),
                           QUESTIONS["refer"][r["disaster_type"]], 160)
                ms = round((time.perf_counter() - t0) * 1000)
                pred = parse_pred(text, "refer")
                w.writerow([r["id"], r["disaster_type"], r["group"], r["ground_truth"], pred, text, ms, ""])
                print(f"[박스 {i}/{len(rows)}] {r['id']} -> {pred} ({ms}ms) {text[:60]}", flush=True)
            except Exception as e:
                w.writerow([r["id"], r["disaster_type"], r["group"], r["ground_truth"], "error", "", "", str(e)])
                print(f"[박스 {i}/{len(rows)}] {r['id']} -> ERROR {str(e)[:150]}", flush=True)
            f.flush()
            if i % 20 == 0:
                torch.cuda.empty_cache()

    # 2) VQA
    labels = {r["eval_id"]: r for r in csv.DictReader(open(LABELS, encoding="utf-8-sig"))}
    by_id = {r["id"]: r for r in rows}
    done = done_ids(OUT_VQA)
    new = not Path(OUT_VQA).exists()
    with open(OUT_VQA, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["id", "color_raw", "color", "color_answer", "density_raw", "density", "density_answer", "ms_2q"])
        for i, (eid, lab) in enumerate(labels.items(), 1):
            if eid in done:
                continue
            img = load_disaster_image(by_id[eid])
            t0 = time.perf_counter()
            res = {}
            for k, (q, opts) in VQA_Q.items():
                raw = ask(tokenizer, model, image_processor, img, q, 8)
                res[k] = (raw, normalize(raw, opts))
            ms = round((time.perf_counter() - t0) * 1000)
            w.writerow([eid, res["color"][0], res["color"][1], lab["color"],
                        res["density"][0], res["density"][1], lab["density"], ms])
            f.flush()
            print(f"[VQA {i}/{len(labels)}] {eid} 색 {res['color'][1]}(정답 {lab['color']}) "
                  f"농도 {res['density'][1]}(정답 {lab['density']}) {ms}ms", flush=True)

    # 요약
    rs = list(csv.DictReader(open(OUT_REFER, encoding="utf-8-sig")))
    print("\n[탐지] 그룹별 '박스 있음' 비율")
    for (dt, g), n in sorted(Counter((r["disaster_type"], r["group"]) for r in rs).items()):
        y = sum(1 for r in rs if r["disaster_type"] == dt and r["group"] == g and r["prediction"] == "yes")
        print(f"  {dt:9s} {g:8s} {y}/{n}")
    vs = list(csv.DictReader(open(OUT_VQA, encoding="utf-8-sig")))
    print(f"\n[VQA] {len(vs)}장")
    for k in VQA_Q:
        ok = sum(r[k] == r[f"{k}_answer"] for r in vs)
        dist = Counter(r[k] for r in vs)
        print(f"  {k:8s} 정확도 {ok}/{len(vs)}  모델 답 분포 {dict(dist)}  정답 분포 {dict(Counter(r[k + '_answer'] for r in vs))}")
        for a in VQA_Q[k][1]:
            sub = [r for r in vs if r[f"{k}_answer"] == a]
            if sub:
                print(f"     정답 {a:6s}: {sum(r[k] == a for r in sub)}/{len(sub)} 맞춤")
    print("saved:", OUT_REFER, OUT_VQA)


if __name__ == "__main__":
    main()
