import json
import os
import shutil

import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer

SRC = "/mnt/c/Users/amorj/GeoChat/checkpoints/geochat-merged-v8"
DST = os.path.expanduser("~/geochat-llava-hf-v8")
PAD_VOCAB = 32064  # 32000 + <image>(32000) + 여유 (표준 LLaVA와 동일한 크기)

os.makedirs(DST, exist_ok=True)
wm = json.load(open(os.path.join(SRC, "pytorch_model.bin.index.json")))["weight_map"]
shards = sorted(set(wm.values()))


def map_key(k):
    if k.endswith("rotary_emb.inv_freq"):
        return None
    if k == "lm_head.weight":
        return "language_model.lm_head.weight"
    if k.startswith("model.mm_projector.0."):
        return "multi_modal_projector.linear_1." + k[len("model.mm_projector.0."):]
    if k.startswith("model.mm_projector.2."):
        return "multi_modal_projector.linear_2." + k[len("model.mm_projector.2."):]
    p = "model.vision_tower.vision_tower."
    if k.startswith(p):
        return "vision_tower." + k[len(p):]
    if k.startswith("model."):
        return "language_model." + k
    raise KeyError(k)


def pad_rows(t):
    if t.shape[0] == PAD_VOCAB:
        return t
    out = torch.zeros((PAD_VOCAB,) + tuple(t.shape[1:]), dtype=t.dtype)
    out[: t.shape[0]] = t
    return out


new_map = {}
total = 0
for i, shard in enumerate(shards, 1):
    print("loading", shard, flush=True)
    sd = torch.load(os.path.join(SRC, shard), map_location="cpu", weights_only=True)
    out = {}
    for k in list(sd.keys()):
        v = sd.pop(k)
        nk = map_key(k)
        if nk is None:
            continue
        v = v.to(torch.float16).contiguous()
        if nk in ("language_model.model.embed_tokens.weight", "language_model.lm_head.weight"):
            v = pad_rows(v)
        out[nk] = v
        total += v.numel() * 2
    fn = "model-%05d-of-%05d.safetensors" % (i, len(shards))
    save_file(out, os.path.join(DST, fn), metadata={"format": "pt"})
    for nk in out:
        new_map[nk] = fn
    print("saved", fn, len(out), "tensors", flush=True)
    del sd, out

json.dump({"metadata": {"total_size": total}, "weight_map": new_map},
          open(os.path.join(DST, "model.safetensors.index.json"), "w"), indent=1)

cfg = {
    "architectures": ["LlavaForConditionalGeneration"],
    "model_type": "llava",
    "image_token_index": 32000,
    "projector_hidden_act": "gelu",
    "vision_feature_layer": -2,
    "vision_feature_select_strategy": "default",
    "torch_dtype": "float16",
    "vocab_size": PAD_VOCAB,
    "text_config": {
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "vocab_size": PAD_VOCAB, "hidden_size": 4096, "intermediate_size": 11008,
        "num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 32,
        "hidden_act": "silu", "max_position_embeddings": 4096, "rms_norm_eps": 1e-05,
        "rope_theta": 10000.0, "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0,
        "tie_word_embeddings": False, "torch_dtype": "float16",
    },
    "vision_config": {
        "model_type": "clip_vision_model", "hidden_size": 1024, "intermediate_size": 4096,
        "num_hidden_layers": 24, "num_attention_heads": 16, "image_size": 504,
        "patch_size": 14, "projection_dim": 768, "vocab_size": 32000,
        "hidden_act": "quick_gelu", "num_channels": 3, "layer_norm_eps": 1e-05,
    },
}
json.dump(cfg, open(os.path.join(DST, "config.json"), "w"), indent=2)

json.dump({
    "crop_size": {"height": 504, "width": 504}, "do_center_crop": True,
    "do_convert_rgb": True, "do_normalize": True, "do_rescale": True, "do_resize": True,
    "image_mean": [0.48145466, 0.4578275, 0.40821073],
    "image_std": [0.26862954, 0.26130258, 0.27577711],
    "image_processor_type": "CLIPImageProcessor", "processor_class": "LlavaProcessor",
    "resample": 3, "rescale_factor": 0.00392156862745098, "size": {"shortest_edge": 504},
}, open(os.path.join(DST, "preprocessor_config.json"), "w"), indent=2)

json.dump({
    "image_token": "<image>", "num_additional_image_tokens": 1, "patch_size": 14,
    "processor_class": "LlavaProcessor", "vision_feature_select_strategy": "default",
}, open(os.path.join(DST, "processor_config.json"), "w"), indent=2)

shutil.copy(os.path.join(SRC, "generation_config.json"), DST)

tok = AutoTokenizer.from_pretrained(SRC, use_fast=False)
tok.add_tokens(["<image>"], special_tokens=True)
assert tok.convert_tokens_to_ids("<image>") == 32000, tok.convert_tokens_to_ids("<image>")
tok.save_pretrained(DST)
print("DONE ->", DST)