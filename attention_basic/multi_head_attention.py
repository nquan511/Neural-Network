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
def estimate_loss():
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

class Head(nn.Module):
    """ One head of self-attention """
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size))) # This is not a parameter => not trainnable, but a buffer that will be part of the model's state

        self.dropout = nn.Dropout(dropout) # dropout layer for regularization
    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x) # (B, T, head_size)
        q = self.query(x) # (B, T, head_size)
        wei = q @ k.transpose(-2, -1)* k.shape[-1]**-0.5 # (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf')) # (B, T, T)
        wei = F.softmax(wei, dim=-1) # (B, T, T)
        wei = self.dropout(wei) # apply dropout to the attention weights
        v = self.value(x) # (B, T, head_size)
        out = wei @ v # (B, T, head_size)
        return out


class CachedHead(nn.Module):
  """One head of self-attention with KV caching and sliding-window eviction."""

  def __init__(self, head_size, block_size):
    super().__init__()
    self.block_size = block_size
    self.key = nn.Linear(n_embd, head_size, bias=False)
    self.query = nn.Linear(n_embd, head_size, bias=False)
    self.value = nn.Linear(n_embd, head_size, bias=False)
    self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
    self.dropout = nn.Dropout(dropout)

  def forward(self, x, past_kv=None):
    B, T_q, C = x.shape

    # 1. Project only incoming tokens (Q is not cached; K and V are)
    q = self.query(x)  # (B, T_q, head_size)
    k = self.key(x)  # (B, T_q, head_size)
    v = self.value(x)  # (B, T_q, head_size)

    # 2. Append to existing KV cache if present
    if past_kv is not None:
      prev_k, prev_v = past_kv
      k = torch.cat([prev_k, k], dim=1)
      v = torch.cat([prev_v, v], dim=1)

    # 3. Sliding-window eviction: keep only the most recent block_size tokens
    if k.shape[1] > self.block_size:
      k = k[:, -self.block_size :, :]
      v = v[:, -self.block_size :, :]

    T_k = k.shape[1]

    # 4. Attention scores: (B, T_q, head_size) @ (B, head_size, T_k) -> (B, T_q, T_k)
    wei = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)

    # 5. Causal mask only needed when T_q > 1 (prefill / chunked prefill)
    if T_q > 1:
      mask = self.tril[T_k - T_q : T_k, :T_k] == 0
      wei = wei.masked_fill(mask, float("-inf"))

    wei = F.softmax(wei, dim=-1)
    wei = self.dropout(wei)

    out = wei @ v  # (B, T_q, head_size)
    return out, (k, v)

class MultiHeadAttention(nn.Module):
    """ Multiple heads of self-attention in parallel """
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(num_heads * head_size, n_embd) # here is the special case when n_embdd = num_heads * head_size so the proj layer is not needed, but we keep it for consistency and flexibility
        self.dropout = nn.Dropout(dropout)
    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1) # (B, T, n_heads * head_size)
        out = self.proj(out) # (B, T, n_embd) # to ensure the final output has the same dimension as the input, note that n_embd can be different from n_heads * head_size
        out = self.dropout(out)
        return out

class FeedForward(nn.Module):
    """ A simple linear layer followed by a non-linearity """
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4*n_embd),
            nn.ReLU(),
            nn.Linear(4*n_embd, n_embd), # to ensure the final output has the same dimension as the input for residual connections
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

class BLock(nn.Module):
    """ Transformer block: communication followed by computation """
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa_head = MultiHeadAttention(n_head, head_size) #
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd) # layer normalization before self-attention
        self.ln2 = nn.LayerNorm(n_embd) # layer normalization before feed-forward

    def forward(self, x):
        x = self.sa_head(self.ln1(x)) + x # residual connection
        x = self.ffwd(self.ln2(x)) + x # residual connection
        return x

# super simple bigram model
class BigramLanguageModel(nn.Module):

    def __init__(self,):
        super().__init__()
        # each token directly reads off the logits for the next token from a lookup table
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.positional_embedding = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*(BLock(n_embd, n_head) for _ in range(n_layer))) # stack of transformer blocks
        self.ln_f = nn.LayerNorm(n_embd) # final layer normalization
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):

        # idx and targets are both (B,T) tensor of integers
        B,T = idx.shape
        tok_emb = self.token_embedding_table(idx) # (B,T,C) - C is now number of embedding dimensions
        pos_emb = self.positional_embedding(torch.arange(T, device=device)) # (T,C)
        x = tok_emb + pos_emb # (B,T,C) # broadcasting positonal embeddings across batch dimension
        x = self.blocks(x) # (B,T,C) - pass through transformer blocks
        x = self.ln_f(x) # (B,T,C) - final layer normalization
        logits = self.lm_head(x) # (B,T,Vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        # idx is (B, T) array of indices in the current context
        for _ in range(max_new_tokens):
            # crop idx to the last block_size tokens
            idx_cond = idx[:, -block_size:] # (B, T)
            # get the predictions
            logits, loss = self(idx_cond)
            # focus only on the last time step
            logits = logits[:, -1, :] # becomes (B, C)
            # apply softmax to get probabilities
            probs = F.softmax(logits, dim=-1) # (B, C)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1) # (B, 1)
            # append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
        return idx

if __name__ == '__main__':
    model = BigramLanguageModel()
    m = model.to(device)

    # create a PyTorch optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    print("Starting training...", flush=True)
    for iter in range(5):
        if iter % 1 == 0:
            print(f"Estimating loss at step {iter}...", flush=True)
            losses = estimate_loss()
            print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}", flush=True)

        xb, yb = get_batch('train')
        logits, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        print(f"Finished step {iter}, loss={loss.item():.4f}", flush=True)

    context = torch.zeros((1, 1), dtype=torch.long, device=device)
    print(decode(m.generate(context, max_new_tokens=100)[0].tolist()), flush=True)

    # Quick smoke test: prefill (5 tokens) -> decode (4 tokens, triggering eviction past block_size=8)
    # torch.manual_seed(0)
    # head = CachedHead(head_size=16, block_size=block_size)

    # x_prefill = torch.randn(1, 5, n_embd)
    # out_prefill, kv = head(x_prefill, past_kv=None)
    # print("Prefill out:", out_prefill.shape, "KV len:", kv[0].shape[1])

    # for step in range(4):
    #     x_step = torch.randn(1, 1, n_embd)
    #     out_step, kv = head(x_step, past_kv=kv)
    #     print(f"Step {step + 1