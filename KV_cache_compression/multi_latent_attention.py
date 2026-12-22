import torch
import torch.nn as nn
from torch.nn import functional as F

# hyperparameters
batch_size = 16 # how many independent sequences will we process in parallel?
block_size = 64 # what is the maximum context length for predictions?
max_iters = 10
eval_interval = 5
learning_rate = 3e-4
device = 'cpu'
eval_iters = 200
n_embd = 128 # size of the embedding vector for each token 
n_head = 4 # number of heads in the multi-head attention
n_layer = 2 # number of transformer blocks
dropout = 0.2
# ------------

torch.manual_seed(1337)

with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# here are all the unique characters that occur in this text
chars = sorted(list(set(text)))
vocab_size = len(chars)
# create a mapping from characters to integers
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
encode = lambda s: [stoi[c] for c in s] # encoder: take a string, output a list of integers
decode = lambda l: ''.join([itos[i] for i in l]) # decoder: take a list of integers, output a string

# Train and test splits
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9*len(data)) # first 90% will be train, rest val
train_data = data[:n]
val_data = data[n:]

# data loading
def get_batch(split):
    # generate a small batch of data of inputs x and targets y
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad()
def estimate_loss(model):
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

def _build_rope_cache(seq_len, dim, device, base=10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # (seq_len, dim // 2)
    emb = torch.cat([freqs, freqs], dim=-1)  # (seq_len, dim)
    return emb.cos(), emb.sin()

def _rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat([-x2, x1], dim=-1)

def apply_rope(x, cos, sin):
    # x: (..., T, dim); cos, sin: (T, dim) or broadcastable
    while cos.ndim < x.ndim:
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
    return (x * cos) + (_rotate_half(x) * sin)


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Latent Attention with Decoupled RoPE (DeepSeek-style)
    and exact matrix absorption on the non-positional (nope) branch.

    Cache format per layer:
      cache = (C, K_pe)
        C    : (B, S, L)         compressed KV latents
        K_pe : (B, 1, S, D_rope) RoPE-encoded shared positional keys
    """

    def __init__(self, num_heads, head_size, latent_dim, rope_dim=None):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.latent_dim = latent_dim
        self.rope_dim = rope_dim if rope_dim is not None else head_size
        assert self.rope_dim % 2 == 0, "rope_dim must be even for RoPE"

        # Content query projection (absorbed) + decoupled RoPE query projection
        self.q_proj = nn.Linear(n_embd, num_heads * head_size, bias=False)
        self.q_rope_proj = nn.Linear(n_embd, num_heads * self.rope_dim, bias=False)

        # Compressed KV latent + shared RoPE key projection
        self.kv_down = nn.Linear(n_embd, latent_dim, bias=False)
        self.k_rope_proj = nn.Linear(n_embd, self.rope_dim, bias=False)

        # Up-projections for non-positional K, V
        self.k_up = nn.Linear(latent_dim, num_heads * head_size, bias=False)
        self.v_up = nn.Linear(latent_dim, num_heads * head_size, bias=False)

        self.proj = nn.Linear(num_heads * head_size, n_embd)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def _causal_mask(self, T_q, S, device):
        if T_q == S and S <= self.tril.shape[0]:
            mask = self.tril[:T_q, :S] == 0
        else:
            q_pos = torch.arange(S - T_q, S, device=device).unsqueeze(1)
            k_pos = torch.arange(S, device=device).unsqueeze(0)
            mask = k_pos > q_pos
        return mask.view(1, 1, T_q, S)

    def _logical_up_weights(self):
        H, D, L = self.num_heads, self.head_size, self.latent_dim
        W_uk = self.k_up.weight.view(H, D, L).transpose(-1, -2)  # (H, L, D)
        W_uv = self.v_up.weight.view(H, D, L).transpose(-1, -2)  # (H, L, D)
        return W_uk, W_uv

    def forward(self, x, kv_cache=None, absorb=False):
        B, T_q, _ = x.shape
        H, D, R = self.num_heads, self.head_size, self.rope_dim

        # 1. Compress new tokens & update (C, K_pe) cache
        c_kv_new = self.kv_down(x)  # (B, T_q, L)
        k_pe_new = self.k_rope_proj(x).view(B, 1, T_q, R)  # (B, 1, T_q, R)

        if kv_cache is not None:
            c_prev, k_pe_prev = kv_cache
            C = torch.cat([c_prev, c_kv_new], dim=1)
            S = C.shape[1]
            # Rotate only the newly arriving tokens at their true positions [S - T_q, ..., S - 1]
            cos_q, sin_q = _build_rope_cache(S, R, x.device)
            cos_new, sin_new = cos_q[S - T_q : S], sin_q[S - T_q : S]
            k_pe_new = apply_rope(k_pe_new, cos_new, sin_new)
            K_pe = torch.cat([k_pe_prev, k_pe_new], dim=2)  # (B, 1, S, R)
        else:
            C = c_kv_new
            S = C.shape[1]
            cos_q, sin_q = _build_rope_cache(S, R, x.device)
            K_pe = apply_rope(k_pe_new, cos_q, sin_q)  # (B, 1, S, R)

        # 2. Queries: content branch + RoPE branch (both at positions [S - T_q, ..., S - 1])
        Q_nope = self.q_proj(x).view(B, T_q, H, D).transpose(1, 2)        # (B, H, T_q, D)
        Q_pe = self.q_rope_proj(x).view(B, T_q, H, R).transpose(1, 2)    # (B, H, T_q, R)
        Q_pe = apply_rope(Q_pe, cos_q[S - T_q : S], sin_q[S - T_q : S])

        # 3. Scores: decoupled RoPE term + absorbed (or explicit) nope term
        scores_pe = Q_pe @ K_pe.transpose(-2, -1)  # (B, H, T_q, S)

        if absorb:
            W_uk, W_uv = self._logical_up_weights()  # (H, L, D)
            Q_tilde = torch.einsum("bhtd,hld->bhtl", Q_nope, W_uk)
            scores_nope = Q_tilde @ C.unsqueeze(1).transpose(-2, -1)  # (B, H, T_q, S)
            scores = ((scores_nope + scores_pe) / ((D + R) ** 0.5))
            scores = scores.masked_fill(self._causal_mask(T_q, S, x.device), float("-inf"))
            A = self.dropout(F.softmax(scores, dim=-1))

            C_tilde = A @ C.unsqueeze(1)  # (B, H, T_q, L)
            O = torch.einsum("bhtl,hld->bhtd", C_tilde, W_uv)  # (B, H, T_q, D)
        else:
            K_nope = self.k_up(C).view(B, S, H, D).transpose(1, 2)  # (B, H, S, D)
            V = self.v_up(C).view(B, S, H, D).transpose(1, 2)       # (B, H, S, D)
            scores_nope = Q_nope @ K_nope.transpose(-2, -1)
            scores = ((scores_nope + scores_pe) / ((D + R) ** 0.5))
            scores = scores.masked_fill(self._causal_mask(T_q, S, x.device), float("-inf"))
            A = self.dropout(F.softmax(scores, dim=-1))
            O = A @ V

        out = O.transpose(1, 2).contiguous().view(B, T_q, H * D)
        out = self.dropout(self.proj(out))
        return out, (C, K_pe)


class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class BLock(nn.Module):
    def __init__(self, n_embd, n_head, latent_dim, rope_dim=None):
        super().__init__()
        head_size = n_embd // n_head
        self.sa_head = MultiHeadAttention(n_head, head_size, latent_dim, rope_dim=rope_dim)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x, kv_cache=None, absorb=False):
        attn_out, new_cache = self.sa_head(self.ln1(x), kv_cache=kv_cache, absorb=absorb)
        x = attn_out + x
        x = self.ffwd(self.ln2(x)) + x
        return x, new_cache


class MLA(nn.Module):
    def __init__(self, latent_dim, rope_dim=None):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        # No learned positional_embedding — positions come from RoPE
        self.blocks = nn.ModuleList(
            [BLock(n_embd, n_head, latent_dim, rope_dim=rope_dim) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None, kv_caches=None, absorb=False):
        B, T = idx.shape
        x = self.token_embedding_table(idx)  # (B, T, n_embd)

        new_caches = []
        for i, block in enumerate(self.blocks):
            layer_cache = kv_caches[i] if kv_caches is not None else None
            x, new_cache = block(x, kv_cache=layer_cache, absorb=absorb)
            new_caches.append(new_cache)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))

        return logits, loss, new_caches

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, absorb=True):
        idx_cond = idx[:, -block_size:]
        logits, _, kv_caches = self(idx_cond, kv_caches=None, absorb=absorb)

        for _ in range(max_new_tokens):
            probs = F.softmax(logits[:, -1, :], dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
            logits, _, kv_caches = self(idx_next, kv_caches=kv_caches, absorb=absorb)

        return idx  