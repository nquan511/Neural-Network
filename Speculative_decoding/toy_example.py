import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

@torch.no_grad()
def speculative_decode(draft, target, input_ids, max_new_tokens=64, gamma=4, temp=0.7):
    out = input_ids.clone()
    eos_id = target.config.eos_token_id
    probs_fn = lambda logits: F.softmax(logits / max(temp, 1e-6), dim=-1)

    while out.shape[1] - input_ids.shape[1] < max_new_tokens:
        draft_ids, draft_probs = [], []
        cur = out
        for _ in range(gamma): # 1. Draft gamma tokens autoregressively
            q = probs_fn(draft(cur).logits[:, -1, :])
            tok = torch.multinomial(q, num_samples=1)
            draft_ids.append(tok)
            draft_probs.append(q)
            cur = torch.cat([cur, tok], dim=-1)

        draft_cat = torch.cat(draft_ids, dim=-1) # (1, gamma)
        # 2. Verify all gamma tokens in ONE target forward pass
        t_logits = target(torch.cat([out, draft_cat], dim=-1)).logits
        start = out.shape[1] - 1
        t_probs = [probs_fn(t_logits[:, start + i, :]) for i in range(gamma + 1)]

        accepted = 0
        for i in range(gamma): # 3. Rejection sampling per drafted token
            tok = draft_ids[i]
            p_tok = t_probs[i].gather(-1, tok)
            q_tok = draft_probs[i].gather(-1, tok).clamp_min(1e-12)
            if torch.rand(1, device=out.device) < torch.minimum(torch.ones_like(p_tok), p_tok / q_tok):
                out = torch.cat([out, tok], dim=-1)
                accepted += 1
                if tok.item() == eos_id:
                    return out
            else: # 4. Resample from residual distribution max(0, p - q)
                adj = F.relu(t_probs[i] - draft_probs[i])
                adj = adj / adj.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                fallback = torch.multinomial(adj, num_samples=1)
                out = torch.cat([out, fallback], dim=-1)
                if fallback.item() == eos_id:
                    return out
                break

        if accepted == gamma: # 5. All accepted -> draw bonus token from target
            bonus = torch.multinomial(t_probs[gamma], num_samples=1)
            out = torch.cat([out, bonus], dim=-1)
            if bonus.item() == eos_id:
                return out
    return out[:, : input_ids.shape[1] + max_new_tokens]

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" else torch.float32
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B")
draft = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", torch_dtype=dtype).to(device).eval()
target = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-3B", torch_dtype=dtype).to(device).eval()
ids = tok("Explain speculative decoding in two sentences:", return_tensors="pt").input_ids.to(device)
print(tok.decode(speculative_decode(draft, target, ids, gamma=4, temp=0.7)[0], skip_special_tokens=True))