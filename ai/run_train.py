import gc
import torch
torch.cuda.set_per_process_memory_fraction(0.92, 0)
_orig_load = torch.load
def _load(*a, **k):
    k.setdefault("weights_only", False)
    return _orig_load(*a, **k)
torch.load = _load

import torch.nn.functional as F
from torch.nn import CrossEntropyLoss
import transformers
from transformers import Trainer
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.llama import modeling_llama
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv

print("transformers", transformers.__version__, "torch", torch.__version__, flush=True)

# ---- patch 1: attention via PyTorch SDPA (no LxL score matrix in memory) ----
_orig_attn_forward = modeling_llama.LlamaAttention.forward

def _sdpa_forward(self, hidden_states, attention_mask=None, position_ids=None,
                  past_key_value=None, output_attentions=False, use_cache=False, **kw):
    bsz, q_len, _ = hidden_states.size()
    if past_key_value is not None or q_len == 1 or output_attentions or bsz != 1:
        return _orig_attn_forward(self, hidden_states, attention_mask=attention_mask,
                                  position_ids=position_ids, past_key_value=past_key_value,
                                  output_attentions=output_attentions, use_cache=use_cache, **kw)
    q = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
    k = self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    v = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    cos, sin = self.rotary_emb(v, seq_len=q_len)
    q, k = apply_rotary_pos_emb(q, k, cos, sin, position_ids)
    pkv = (k, v) if use_cache else None
    k = repeat_kv(k, self.num_key_value_groups)
    v = repeat_kv(v, self.num_key_value_groups)
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    out = out.transpose(1, 2).reshape(bsz, q_len, self.hidden_size)
    return self.o_proj(out), None, pkv

modeling_llama.LlamaAttention.forward = _sdpa_forward

# ---- patch 2: compute lm_head/loss only on answer tokens ----
from geochat.model.language_model.geochat_llama import GeoChatLlamaForCausalLM

def _fwd(self, input_ids=None, attention_mask=None, past_key_values=None, inputs_embeds=None,
         labels=None, use_cache=None, output_attentions=None, output_hidden_states=None,
         images=None, return_dict=None):
    output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
    output_hidden_states = (output_hidden_states if output_hidden_states is not None
                            else self.config.output_hidden_states)
    return_dict = return_dict if return_dict is not None else self.config.use_return_dict
    input_ids, attention_mask, past_key_values, inputs_embeds, labels = \
        self.prepare_inputs_labels_for_multimodal(input_ids, attention_mask, past_key_values, labels, images)
    outputs = self.model(input_ids=input_ids, attention_mask=attention_mask,
                         past_key_values=past_key_values, inputs_embeds=inputs_embeds,
                         use_cache=use_cache, output_attentions=output_attentions,
                         output_hidden_states=output_hidden_states, return_dict=return_dict)
    hidden = outputs[0]
    if labels is None:
        logits = self.lm_head(hidden)
        if not return_dict:
            return (logits,) + outputs[1:]
        return CausalLMOutputWithPast(loss=None, logits=logits, past_key_values=outputs.past_key_values,
                                      hidden_states=outputs.hidden_states, attentions=outputs.attentions)
    shift_labels = labels[..., 1:].contiguous().view(-1)
    sel = shift_labels != -100
    h = hidden[..., :-1, :].contiguous().view(-1, hidden.size(-1))[sel]
    loss = CrossEntropyLoss()(self.lm_head(h).float(), shift_labels[sel].to(h.device))
    if not return_dict:
        return (loss,) + outputs[1:]
    return CausalLMOutputWithPast(loss=loss, logits=None, past_key_values=outputs.past_key_values,
                                  hidden_states=outputs.hidden_states, attentions=outputs.attentions)

GeoChatLlamaForCausalLM.forward = _fwd

# ---- patch 3: memory log every 8 samples + OOM retry/skip ----
_orig_ts = Trainer.training_step
_n = [0]

def _ts(self, model, inputs):
    out = None
    for attempt in range(2):
        try:
            out = _orig_ts(self, model, inputs)
            break
        except torch.OutOfMemoryError:
            pass
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[oom] sample {_n[0] + 1} failed (attempt {attempt + 1}), cache cleared", flush=True)
    if out is None:
        print(f"[oom] sample {_n[0] + 1} SKIPPED", flush=True)
        out = torch.zeros((), device=next(model.parameters()).device)
    _n[0] += 1
    if _n[0] % 8 == 0:
        print(f"[mem] sample {_n[0]}  peak_alloc={torch.cuda.max_memory_allocated()/2**30:.2f} GiB  "
              f"reserved={torch.cuda.memory_reserved()/2**30:.2f} GiB", flush=True)
    return out
Trainer.training_step = _ts

from geochat.train.train import train
train()