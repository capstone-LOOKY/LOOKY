"""Evaluate GeoChat-7B (4-bit) with or without the QLoRA adapter on eval_set_200.csv.
usage:
  python run_eval_ft.py --mode refer  --out eval_results_200_refer_v1.csv
  python run_eval_ft.py --mode refer  --adapter checkpoints/geochat-lora-v1 --out eval_results_200_refer_ft.csv
  python run_eval_ft.py --mode yesno  --adapter checkpoints/geochat-lora-v1 --out eval_results_200_ft.csv
"""
import argparse
import csv
import os
import re
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from PIL import Image

from geochat.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from geochat.conversation import conv_templates, SeparatorStyle
from geochat.model.builder import load_pretrained_model
from geochat.utils import disable_torch_init
from geochat.mm_utils import process_images, tokenizer_image_token, get_model_name_from_path, KeywordsStoppingCriteria

BASE_PATH = "checkpoints/geochat-7B"
LANDSLIDE_BASE = Path("datasets/landslide/archive/TrainData")
BOX_PATTERN = re.compile(r"<-?\d+><-?\d+><-?\d+><-?\d+>\|<-?\d+>")

QUESTIONS = {
    "yesno": {
        "wildfire": "Is there a wildfire in this image?",
        "landslide": "Is there a landslide in this image?",
    },
    "refer": {
        "wildfire": "[refer] where is <p>wildfire</p> ?",
        "landslide": "[refer] where is <p>landslide</p> ?",
    },
}


class ImgArgs:
    image_aspect_ratio = "pad"


def load_disaster_image(row):
    if row["disaster_type"] == "wildfire":
        return Image.open(row["path"]).convert("RGB")
    full_path = LANDSLIDE_BASE / row["path"]
    with h5py.File(full_path, "r") as f:
        img = f["img"][:]
    rgb = img[:, :, [3, 2, 1]]
    lo, hi = np.percentile(rgb, [2, 98])
    rgb = np.clip((rgb - lo) / (hi - lo), 0, 1)
    arr = (rgb * 255).astype(np.uint8)
    return Image.fromarray(arr).resize((512, 512), Image.NEAREST)


def parse_pred(text, mode):
    if mode == "refer":
        return "yes" if BOX_PATTERN.search(text) else "no"
    low = text.strip().lower()
    if low.startswith("yes"):
        return "yes"
    if low.startswith("no"):
        return "no"
    return "unclear"


def load_model(adapter):
    disable_torch_init()
    model_name = get_model_name_from_path(BASE_PATH)
    tokenizer, model, image_processor, _ = load_pretrained_model(
        BASE_PATH, None, model_name, False, True, device="cuda"
    )
    if adapter:
        nl_path = os.path.join(adapter, "non_lora_trainables.bin")
        if os.path.exists(nl_path):
            nl = torch.load(nl_path, map_location="cpu")
            nl = {(k[11:] if k.startswith("base_model.") else k): v for k, v in nl.items()}
            if any(k.startswith("model.model.") for k in nl):
                nl = {(k[6:] if k.startswith("model.") else k): v for k, v in nl.items()}
            try:
                res = model.load_state_dict(nl, strict=False)
                print("non_lora keys:", len(nl), "unexpected:", len(res.unexpected_keys))
            except Exception as e:
                print("non_lora load skipped:", str(e)[:200])
        from peft import PeftModel
        pm = PeftModel.from_pretrained(model, adapter)
        pm.eval()
        model = pm.base_model.model  # LoRA layers are injected in place
        print("LoRA adapter loaded from", adapter)
    else:
        print("No adapter: base model")
    return tokenizer, model, image_processor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["yesno", "refer"], required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval_csv", default="eval_set_200.csv")
    ap.add_argument("--max_new_tokens", type=int, default=None)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    max_new = args.max_new_tokens or (64 if args.mode == "yesno" else 256)

    tokenizer, model, image_processor = load_model(args.adapter)
    conv_mode = "llava_v1"

    with open(args.eval_csv, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if args.limit:
        rows = rows[: args.limit]

    done_ids = set()
    if Path(args.out).exists():
        with open(args.out, encoding="utf-8-sig") as f:
            done_ids = {r["id"] for r in csv.DictReader(f)}
        print("already done:", len(done_ids))

    write_header = not Path(args.out).exists()
    out_f = open(args.out, "a", newline="", encoding="utf-8-sig")
    writer = csv.writer(out_f)
    if write_header:
        writer.writerow(["id", "disaster_type", "group", "ground_truth", "prediction", "raw_output", "elapsed_ms", "error"])

    for i, row in enumerate(rows):
        if row["id"] in done_ids:
            continue
        try:
            t0 = time.perf_counter()
            image = load_disaster_image(row)
            image_tensor = process_images([image], image_processor, ImgArgs())
            if type(image_tensor) is list:
                image_tensor = [t.to(model.device, dtype=torch.float16) for t in image_tensor]
            else:
                image_tensor = image_tensor.to(model.device, dtype=torch.float16)

            conv = conv_templates[conv_mode].copy()
            question = QUESTIONS[args.mode][row["disaster_type"]]
            if model.config.mm_use_im_start_end:
                inp = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + "\n" + question
            else:
                inp = DEFAULT_IMAGE_TOKEN + "\n" + question
            conv.append_message(conv.roles[0], inp)
            conv.append_message(conv.roles[1], None)
            prompt = conv.get_prompt()

            input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).cuda()
            stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
            stopping_criteria = KeywordsStoppingCriteria([stop_str], tokenizer, input_ids)

            with torch.inference_mode():
                output_ids = model.generate(
                    input_ids,
                    images=image_tensor,
                    do_sample=False,
                    max_new_tokens=max_new,
                    use_cache=True,
                    stopping_criteria=[stopping_criteria],
                )
            outputs = tokenizer.decode(output_ids[0, input_ids.shape[1]:], skip_special_tokens=True).strip()
            elapsed_ms = round((time.perf_counter() - t0) * 1000)
            pred = parse_pred(outputs, args.mode)

            writer.writerow([row["id"], row["disaster_type"], row["group"], row["ground_truth"], pred, outputs, elapsed_ms, ""])
            safe = outputs[:70].encode("ascii", "replace").decode("ascii")
            print("[%d/%d] %s -> %s (%dms) [%s]" % (i + 1, len(rows), row["id"], pred, elapsed_ms, safe))
        except Exception as e:
            writer.writerow([row["id"], row["disaster_type"], row["group"], row["ground_truth"], "error", "", "", str(e)])
            print("[%d/%d] %s -> ERROR: %s" % (i + 1, len(rows), row["id"], str(e)[:200].encode("ascii", "replace").decode("ascii")))
        out_f.flush()
        if (i + 1) % 20 == 0:
            torch.cuda.empty_cache()

    out_f.close()
    print("done. results:", args.out)


if __name__ == "__main__":
    main()