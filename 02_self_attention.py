"""
STEP 2 — SELF-ATTENTION, BUILT UP STEP BY STEP
==============================================
Run:  python 02_self_attention.py     (instant, no training)

Problem from step 1: each character only sees itself. We want character #5 to be able to
"look back" at characters #1..#4 and gather useful information from them.

Rules:
  * a character may only look at the PAST, never the future (otherwise predicting the
    next character would be cheating). This is called a "causal mask".
  * different past characters should matter by different amounts. Self-attention lets the
    model LEARN those amounts.

We get there in 4 versions:
  v1: average of the past with for-loops          (works, slow)
  v2: same average with one matrix multiply       (the "trick")
  v3: same thing written with softmax             (the form attention uses)
  v4: self-attention: weights are LEARNED from the data via queries & keys
"""
import torch
import torch.nn as nn
from torch.nn import functional as F

def section(title):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)

# ---------------------------------------------------------------------------------------------
section("The trick: a lower-triangular matrix multiply = 'average of everything so far'")
# ---------------------------------------------------------------------------------------------
torch.manual_seed(42)
a = torch.tril(torch.ones(3, 3))           # lower triangle of 1s
a = a / torch.sum(a, 1, keepdim=True)      # each row sums to 1  -> row t averages rows 0..t
b = torch.randint(0, 10, (3, 2)).float()
c = a @ b
print("a (weights; row t = how much to take from each position) =\n", a)
print("b (the values at each position) =\n", b)
print("c = a @ b  (row t = average of b's rows 0..t) =\n", c)

# Toy data: B=4 sequences, T=8 positions, C=2 numbers ("channels") per position
torch.manual_seed(1337)
B, T, C = 4, 8, 2
x = torch.randn(B, T, C)

# v1: for-loops — x_bow[b, t] = mean of x[b, 0..t]   ("bow" = bag of words)
xbow = torch.zeros((B, T, C))
for b in range(B):
    for t in range(T):
        xbow[b, t] = torch.mean(x[b, :t + 1], 0)

# v2: same thing as ONE matrix multiply
wei = torch.tril(torch.ones(T, T))
wei = wei / wei.sum(1, keepdim=True)
xbow2 = wei @ x                         # (T, T) @ (B, T, C) -> (B, T, C)

# v3: same thing with softmax. -inf on the future -> softmax gives it 0 weight.
tril = torch.tril(torch.ones(T, T))
wei = torch.zeros((T, T))               # all past positions equally interesting (for now)
wei = wei.masked_fill(tril == 0, float('-inf'))
wei = F.softmax(wei, dim=-1)
xbow3 = wei @ x

section("v1 (loops) == v2 (matmul) == v3 (softmax)?")
print("v1 == v2:", torch.allclose(xbow, xbow2))
print("v1 == v3:", torch.allclose(xbow, xbow3))
print("v3 weight matrix (equal weights on the past, 0 on the future):\n", wei)

# ---------------------------------------------------------------------------------------------
section("v4: SELF-ATTENTION — the weights are no longer equal, they are learned")
# ---------------------------------------------------------------------------------------------
# Every position emits 3 vectors:
#   query  "what am I looking for?"
#   key    "what do I contain?"
#   value  "what I will hand over if you pick me"
# affinity(i, j) = query_i · key_j   -> high when j has what i is looking for
torch.manual_seed(1337)
B, T, C = 4, 8, 32
x = torch.randn(B, T, C)

head_size = 16
key = nn.Linear(C, head_size, bias=False)
query = nn.Linear(C, head_size, bias=False)
value = nn.Linear(C, head_size, bias=False)
k = key(x)    # (B, T, 16)
q = query(x)  # (B, T, 16)

wei = q @ k.transpose(-2, -1) * head_size ** -0.5   # (B,T,16) @ (B,16,T) -> (B,T,T) affinities
wei = wei.masked_fill(tril == 0, float('-inf'))      # no peeking at the future
wei = F.softmax(wei, dim=-1)                         # each row -> probabilities summing to 1
v = value(x)
out = wei @ v                                        # weighted sum of values  (B, T, 16)

print("output shape:", tuple(out.shape))
print("attention weights for sequence 0 (row = position, col = which past position it attends to):")
print(wei[0].detach().numpy().round(2))
print("Notice: rows are no longer uniform — each position decides how much each past position matters.")

# ---------------------------------------------------------------------------------------------
section("Why multiply by head_size ** -0.5 ('scaled' attention)?")
# ---------------------------------------------------------------------------------------------
k = torch.randn(B, T, head_size)
q = torch.randn(B, T, head_size)
print("variance without scaling:", round((q @ k.transpose(-2, -1)).var().item(), 2), "(grows with head_size)")
print("variance with scaling   :", round((q @ k.transpose(-2, -1) * head_size ** -0.5).var().item(), 2), "(~1)")
scores = torch.tensor([0.1, -0.2, 0.3, -0.2, 0.5])
print("softmax(scores)    :", torch.softmax(scores, dim=-1).numpy().round(3))
print("softmax(scores * 8):", torch.softmax(scores * 8, dim=-1).numpy().round(3),
      "<- too 'peaky', nearly one-hot")
print("Big numbers make softmax pick just ONE position, so we scale them back down.")

# ---------------------------------------------------------------------------------------------
section("LayerNorm (used inside the transformer block): normalize each row to mean 0, std 1")
# ---------------------------------------------------------------------------------------------
class LayerNorm1d:
    def __init__(self, dim, eps=1e-5):
        self.eps = eps
        self.gamma = torch.ones(dim)   # learnable scale
        self.beta = torch.zeros(dim)   # learnable shift

    def __call__(self, x):
        xmean = x.mean(1, keepdim=True)
        xvar = x.var(1, keepdim=True)
        xhat = (x - xmean) / torch.sqrt(xvar + self.eps)
        return self.gamma * xhat + self.beta

torch.manual_seed(1337)
x = LayerNorm1d(100)(torch.randn(32, 100) * 5 + 3)   # 32 vectors with mean ~3, std ~5
print(f"one row after LayerNorm: mean={x[0].mean():.3f}, std={x[0].std():.3f}")
print("This keeps numbers in a healthy range as they flow through many layers.")

print("\nNext: 03_gpt.py puts this inside Head -> MultiHeadAttention -> Block -> GPT and trains it.")
