"""
STEP 3 — THE FULL TRANSFORMER (a tiny GPT)
==========================================
Run:  python 03_gpt.py     (small model, ~0.2M params, a couple of minutes on a laptop)

Same recipe as 01_bigram.py (data -> batches -> model -> training loop -> generation),
but the model now contains the transformer pieces:

  Head                one head of self-attention (from 02_self_attention.py)
  MultiHeadAttention  several heads in parallel, results concatenated
  FeedForward         a small per-position neural network ("think about what you gathered")
  Block               transformer block = attention (communicate) + feed-forward (compute)
  GPTLanguageModel    embeddings -> N blocks -> scores for the next character

Data flow for one prediction:

  "To be or" -> token ids -> token embedding + position embedding
             -> Block -> Block -> ... -> LayerNorm -> Linear -> 65 scores -> softmax -> next char
"""
import torch
import torch.nn as nn
from torch.nn import functional as F

# ---------------------------------------------------------------------------------------------
# Hyperparameters ("settings" chosen by us, not learned)
# ---------------------------------------------------------------------------------------------
# Large model from the lecture (10.7M params, needs a GPU): batch_size=64, block_size=256,
# learning_rate=3e-4, n_embd=384, n_head=6, n_layer=6, dropout=0.2
batch_size = 16       # how many independent chunks we process in parallel
block_size = 32       # max context length: how many past chars the model can see
max_iters = 5000
eval_interval = 500   # print the loss every 500 steps
learning_rate = 1e-3
n_embd = 64           # size of the vector that represents each character
n_head = 4            # attention heads per block
n_layer = 4           # how many transformer blocks stacked
dropout = 0.0         # randomly switch off neurons during training to avoid memorizing
eval_iters = 200
max_new_tokens = 2000 # how many characters to generate at the end
device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'

torch.manual_seed(1337)

# ---------------------------------------------------------------------------------------------
# Data (identical to 01_bigram.py)
# ---------------------------------------------------------------------------------------------
with open('data/input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

def get_batch(split):
    d = train_data if split == 'train' else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i:i + block_size] for i in ix])
    y = torch.stack([d[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

# ---------------------------------------------------------------------------------------------
# Model components
# ---------------------------------------------------------------------------------------------
class Head(nn.Module):
    """ONE head of self-attention: each position gathers info from earlier positions."""

    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)    # "what do I contain?"
        self.query = nn.Linear(n_embd, head_size, bias=False)  # "what am I looking for?"
        self.value = nn.Linear(n_embd, head_size, bias=False)  # "what do I hand over?"
        # lower-triangular mask: position t can only see positions <= t (no peeking at the future)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)    # (B, T, hs)
        q = self.query(x)  # (B, T, hs)
        # attention scores: how relevant is each past position to me?  scaled by 1/sqrt(head_size)
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5         # (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))  # hide the future
        wei = F.softmax(wei, dim=-1)                                 # -> weights that sum to 1
        wei = self.dropout(wei)
        v = self.value(x)  # (B, T, hs)
        return wei @ v     # weighted sum of values  (B, T, hs)


class MultiHeadAttention(nn.Module):
    """Several heads in parallel. Each can specialise (e.g. one tracks vowels, another spaces)."""

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(head_size * num_heads, n_embd)  # mix the heads' outputs back together
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)  # glue head outputs side by side
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    """A small neural net applied to each position on its own: 'think about what you gathered'."""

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


class Block(nn.Module):
    """Transformer block: communication (attention) followed by computation (feed-forward)."""

    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        # "x + ..." is a residual (skip) connection: each block ADDS information instead of
        # replacing it. This is what makes deep stacks of blocks trainable.
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class GPTLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)     # WHAT the character is
        self.position_embedding_table = nn.Embedding(block_size, n_embd)  # WHERE it is in the chunk
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)              # final layer norm
        self.lm_head = nn.Linear(n_embd, vocab_size)  # vector -> 65 scores, one per possible next char
        self.apply(self._init_weights)

    def _init_weights(self, module):
        # start with small random weights; makes training more stable
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)                                 # (B, T, C)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))   # (T, C)
        x = tok_emb + pos_emb   # (B, T, C)
        x = self.blocks(x)      # (B, T, C)
        x = self.ln_f(x)        # (B, T, C)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]   # can only see the last block_size characters
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]         # scores for the next character
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

# ---------------------------------------------------------------------------------------------
# Training loop (same 4 steps as 01_bigram.py)
# ---------------------------------------------------------------------------------------------
model = GPTLanguageModel().to(device)
print(f"device={device}  steps={max_iters}")
print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters")

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

for step in range(max_iters):
    if step % eval_interval == 0 or step == max_iters - 1:
        losses = estimate_loss()
        print(f"step {step:5d}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    xb, yb = get_batch('train')
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# ---------------------------------------------------------------------------------------------
# Text generation
# ---------------------------------------------------------------------------------------------
print("-" * 60)
context = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decode(model.generate(context, max_new_tokens=max_new_tokens)[0].tolist()))
