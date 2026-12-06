import json
import os
import random
import re
import shutil
import sys

import torch
from PIL import Image
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, CLIPImageProcessor, LlavaForConditionalGeneration

from llmcompressor import oneshot
from llmcompressor.modifiers.awq import AWQModifier
from llmcompressor.modifiers.transform.awq.mappings import AWQMapping

MODEL = os.path.expanduser("~/geochat-llava-hf-v8")
OUT = os.path.expanduser("~/geochat-llava-awq-w4a16-v8")
TRAIN_JSON = "/mnt/c/Users/amorj/GeoChat/train_instruct_v8_png.json"
DATA_ROOT = "/mnt/c/Users/amorj/GeoChat"
N_PER_GROUP = int(sys.argv[1]) if len(sys.argv) > 1 else 16
IMG_TOKEN, N_IMG = 32000, 1296
SYS = ("A chat between a curious human and an artificial intelligence assistant. "
       "The assistant gives helpful, detailed, and polite answers to the human's questions.")


def expand2square(img, bg):
    w, h = img.size
    if w == h:
        return img
    s = max(w, h)
    out = Image.new(img.mode, (s, s), bg)
    out.paste(img, (0, (s - h) // 2) if w > h else ((s - w) // 2, 0))
    return out


def build_ids(tok, question):
    prompt = f"{SYS} USER: <image>\n{question} ASSISTANT:"
    chunks = [tok(c).input_ids for c in prompt.split("<image>")]
    ids, off = [], 0
    if chunks and chunks[0] and chunks[0][0] == tok.bos_token_id:
        off = 1
        ids.append(chunks[0][0])
    parts = []
    for i, c in enumerate(chunks):
        parts.append(c)
        if i < len(chunks) - 1:
            parts.append([IMG_TOKEN] * (off + 1))
    for x in parts:
        ids.extend(x[off:])
    out = []
    for t in ids:
        out.extend([IMG_TOKEN] * N_IMG if t == IMG_TOKEN else [t])
    return out


tok = AutoTokenizer.from_pretrained(MODEL, use_fast=False)
proc = CLIPImageProcessor.from_pretrained(MODEL)
mean_bg = tuple(int(x * 255) for x in proc.image_mean)

# --- 보정 데이터: 1차 학습 데이터에서 4개 묶음을 같은 개수로 ---
data = json.load(open(TRAIN_JSON, encoding="utf-8"))
groups = {}
for d in data:
    m = re.match(r"train_(landslide|wildfire)_(pos|neg)_", d["id"])
    if m:
        groups.setdefault(m.groups(), []).append(d)
print({k: len(v) for k, v in groups.items()}, flush=True)
random.seed(0)
picked = []
for k in sorted(groups):
    picked += random.sample(groups[k], min(N_PER_GROUP, len(groups[k])))
random.shuffle(picked)

samples = []
for d in picked:
    path = os.path.join(DATA_ROOT, d["image"].replace("\\", "/"))
    img = expand2square(Image.open(path).convert("RGB"), mean_bg)
    pv = proc.preprocess(img, return_tensors="pt")["pixel_values"].to(torch.float16)
    q = d["conversations"][0]["value"].replace("<image>\n", "")
    a = d["conversations"][1]["value"]
    ids = build_ids(tok, q) + tok(a, add_special_tokens=False).input_ids + [tok.eos_token_id]
    ids = torch.tensor([ids])
    samples.append({"input_ids": ids, "attention_mask": torch.ones_like(ids), "pixel_values": pv})
print("calibration samples:", len(samples), "tokens each ~", samples[0]["input_ids"].shape[1], flush=True)
loader = DataLoader(samples, batch_size=1, collate_fn=lambda b: b[0])

# --- 모델과 레시피 ---
model = LlavaForConditionalGeneration.from_pretrained(MODEL, torch_dtype=torch.float16)
LM = "re:.*language_model.*"
mappings = [
    AWQMapping(LM + "input_layernorm$", [LM + "q_proj$", LM + "k_proj$", LM + "v_proj$"]),
    AWQMapping(LM + "v_proj$", [LM + "o_proj$"]),
    AWQMapping(LM + "post_attention_layernorm$", [LM + "gate_proj$", LM + "up_proj$"]),
    AWQMapping(LM + "up_proj$", [LM + "down_proj$"]),
]
recipe = AWQModifier(
    mappings=mappings,
    ignore=["re:.*lm_head", "re:.*vision_tower.*", "re:.*multi_modal_projector.*"],
    scheme="W4A16_ASYM",
    targets=["Linear"],
    duo_scaling=True,
)

oneshot(
    model=model,
    dataset=loader,
    recipe=recipe,
    num_calibration_samples=len(samples),
    pipeline="sequential",
    sequential_targets=["LlamaDecoderLayer"],
    output_dir=OUT,
)

for f in ["preprocessor_config.json", "processor_config.json", "generation_config.json",
          "tokenizer.model", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json"]:
    src = os.path.join(MODEL, f)
    if os.path.exists(src) and not os.path.exists(os.path.join(OUT, f)):
        shutil.copy(src, OUT)
tok.save_pretrained(OUT)
size = sum(os.path.getsize(os.path.join(OUT, f)) for f in os.listdir(OUT))
print("DONE ->", OUT, "size GB:", round(size / 2**30, 2))