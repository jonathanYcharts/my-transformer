"""
STEP 1 — DATA + BIGRAM MODEL + TRAINING LOOP + TEXT GENERATION
==============================================================
Run:  python 01_bigram.py        (takes ~10 seconds on a laptop)

The goal of a language model is simple: given some text, predict the NEXT character.
This file builds the simplest possible one, the "bigram" model, and shows every
building block we reuse later for the real transformer (03_gpt.py):

    1. load text            -> data/input.txt (all of Shakespeare, ~1M characters)
    2. tokenize             -> turn characters into numbers
    3. batch                -> grab random chunks of text to practice on
    4. model                -> BigramLanguageModel (a 65 x 65 lookup table)
    5. training loop        -> guess, measure error (loss), nudge weights, repeat
    6. generation           -> sample one character at a time
"""
import torch
import torch.nn as nn
from torch.nn import functional as F

torch.manual_seed(1337)  # makes the "random" picks the same on every run, so output is reproducible

# ---------------------------------------------------------------------------------------------
# 1. Load the dataset (Tiny Shakespeare)
# ---------------------------------------------------------------------------------------------
with open('data/input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

print("Length of dataset in characters:", len(text))
print("First 200 characters:\n" + text[:200])
print("-" * 60)

# ---------------------------------------------------------------------------------------------
# 2. Tokenize: every unique character gets an integer id. Our "vocabulary" is 65 characters.
#    (ChatGPT does the same, but with ~100k word-pieces instead of 65 characters.)
# ---------------------------------------------------------------------------------------------
chars = sorted(list(set(text)))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}   # string -> integer
itos = {i: ch for i, ch in enumerate(chars)}   # integer -> string
encode = lambda s: [stoi[c] for c in s]        # "hii" -> [46, 47, 47]
decode = lambda l: ''.join([itos[i] for i in l])  # [46, 47, 47] -> "hii"

print("Vocabulary:", repr(''.join(chars)))
print("vocab_size:", vocab_size)
print("encode('hii there') =", encode("hii there"))
print("decode(encode('hii there')) =", decode(encode("hii there")))
print("-" * 60)

data = torch.tensor(encode(text), dtype=torch.long)

# ---------------------------------------------------------------------------------------------
# 3. Train / validation split + batching
#    The model learns from the first 90%. Every so often we check how well it does on the
#    10% it has never seen (validation). If val loss stops improving, it is memorizing.
# ---------------------------------------------------------------------------------------------
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

batch_size = 32  # how many independent chunks we process in parallel
block_size = 8   # length of each chunk (the max "context" the model sees)

def get_batch(split):
    """Pick `batch_size` random chunks. y is x shifted by one: y[t] is the answer for x[:t+1]."""
    d = train_data if split == 'train' else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i:i + block_size] for i in ix])
    y = torch.stack([d[i + 1:i + block_size + 1] for i in ix])
    return x, y

# One chunk of 8 characters actually contains 8 training examples:
xb, yb = get_batch('train')
print("One training chunk contains", block_size, "examples:")
for t in range(block_size):
    print(f"  given {decode(xb[0, :t + 1].tolist())!r:12} -> predict {decode([yb[0, t].item()])!r}")
print("-" * 60)

# ---------------------------------------------------------------------------------------------
# 4. The Bigram model
#    "Bigram" means pairs. The model looks ONLY at the current character and guesses the
#    next one. Seeing 'q', it should learn that 'u' usually follows. It has no memory of
#    anything before the current character.
# ---------------------------------------------------------------------------------------------
class BigramLanguageModel(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()
        # A 65 x 65 table of numbers, starting out random.
        #   - each row belongs to one current character
        #   - each column belongs to a possible next character
        #   - the number in a cell is a score ("logit") for "how likely is this next character?"
        # Training = adjusting the numbers in this table.
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        # idx and targets are both (B, T) tensors of integers  (B = batch, T = time/position)
        # For every character we look up its row and get 65 scores.
        logits = self.token_embedding_table(idx)  # (B, T, C)  C = vocab_size

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            # cross_entropy wants a flat list of predictions, so flatten B*T positions
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            # "How much score did the model give the character that actually came next?"
            # One number for how wrong the guesses were. Lower is better.
            loss = F.cross_entropy(logits, targets)
        return logits, loss

    def generate(self, idx, max_new_tokens):
        # idx is (B, T): the text so far. We repeatedly append one new character.
        for _ in range(max_new_tokens):
            logits, _ = self(idx)
            logits = logits[:, -1, :]                      # only the last position matters for "what's next"
            probs = F.softmax(logits, dim=-1)              # scores -> probabilities that sum to 1
            idx_next = torch.multinomial(probs, num_samples=1)  # roll a loaded die
            idx = torch.cat((idx, idx_next), dim=1)        # append and continue
        return idx

model = BigramLanguageModel(vocab_size)

@torch.no_grad()
def estimate_loss(eval_iters=200):
    """Average loss over many batches, for both splits (a single batch is too noisy)."""
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out

# Before training: random guessing. Expected loss = -ln(1/65) ≈ 4.17
start = torch.zeros((1, 1), dtype=torch.long)  # start generation from char 0 = newline
print("BEFORE training, loss ≈", round(estimate_loss()['train'], 4), "(random guessing is ~4.17)")
print("Sample:", decode(model.generate(start, max_new_tokens=100)[0].tolist()))
print("-" * 60)

# ---------------------------------------------------------------------------------------------
# 5. Training loop — the same 4 steps used to train every neural network, ChatGPT included:
#      1. make guesses (forward pass)         -> model(xb, yb)
#      2. measure how wrong (the loss)
#      3. work out which way to turn each knob (backpropagation) -> loss.backward()
#      4. turn every knob a tiny bit          -> optimizer.step()
# ---------------------------------------------------------------------------------------------
learning_rate = 1e-2  # too big -> unstable, too small -> painfully slow
max_iters = 3000
eval_interval = 500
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
# 6. Text generation after training
# ---------------------------------------------------------------------------------------------
print("-" * 60)
print("AFTER training sample:")
print(decode(model.generate(start, max_new_tokens=500)[0].tolist()))

# Why it's still not great (loss plateaus ~2.5):
# The model only looks at ONE character to guess the next. After an 'h' it can't tell
# whether it's in "the", "she" or "what". The fix is to let characters look back at
# earlier characters — that's SELF-ATTENTION. Next: 02_self_attention.py
