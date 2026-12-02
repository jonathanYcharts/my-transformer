# My Transformer

A simple character-level model in PyTorch and trained on the Tiny Shakespeare dataset.
From Andrej Karpathy's youtube video "Let's build GPT: from scratch, in code, spelled out".

The repo goes from the simplest possible language model to a working transformer in 3 runnable steps.

## Where each requirement lives

| Requirement | File | Where |
|---|---|---|
| Bigram model | `01_bigram.py` | `class BigramLanguageModel` |
| Self-attention mechanism | `02_self_attention.py` (step-by-step math) and `03_gpt.py` | `class Head` |
| Multi-head attention | `03_gpt.py` | `class MultiHeadAttention` |
| Transformer block | `03_gpt.py` | `class Block` |
| Training loop | `01_bigram.py` and `03_gpt.py` | `for step in range(max_iters)` section |
| Text generation | `01_bigram.py` and `03_gpt.py` | `generate()` method |

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

To leave the virtual environment later: `deactivate`

## Run it

| Command | What it does | Time |
|---|---|---|
| `python 01_bigram.py` | Loads data, tokenizes, trains the bigram model, generates text | ~5 s |
| `python 02_self_attention.py` | Prints how self-attention is built, step by step (no training) | instant |
| `python 03_gpt.py` | Trains a small GPT (0.2M params) and generates 2000 characters of Shakespeare-like text | ~2 min |

### Expected results

The loss shows how wrong the model's guesses are, so lower is better. Random guessing scores ~4.17.

| Model | Validation loss | Sample output |
|---|---|---|
| Bigram (`01_bigram.py`) | ~2.48 | `Hond bon t ashowas wo out cey t we.` |
| Small GPT (`03_gpt.py`) | ~1.82 | `And should worth speak? fellows that...` |
| Large GPT (10.7M params, see below) | ~1.48 (reported in the lecture) | See [`samples/gpt_large_output.txt`](samples/gpt_large_output.txt) (sample output from [Karpathy's repo](https://github.com/karpathy/ng-video-lecture), not generated here) |

**To reproduce the large GPT:** set these values at the top of `03_gpt.py`: `batch_size=64, block_size=256, learning_rate=3e-4, n_embd=384, n_head=6, n_layer=6, dropout=0.2`. It takes ~45 min.

The drop from 2.48 to 1.82 comes from **attention**: the GPT can look back at earlier characters, while the bigram model sees only the current one.

## How it works

1. **Tokenize.** Each of the 65 unique characters gets a number (`'a' -> 39`).
2. **Bigram model.** This is a lookup table: "after character X, how likely is each next character?" It sees only one character, so it can't tell whether an `h` belongs to "the", "she" or "what".
3. **Self-attention.** Each character makes three vectors:
   - a **query**: "what am I looking for?"
   - a **key**: "what do I contain?"
   - a **value**: "what do I pass along?"

   Each character compares its query with the keys of earlier characters, and the best matches get the most weight. It then takes a weighted mix of their values. A mask stops it from looking at future characters.
4. **Multi-head attention.** Several attention heads run in parallel and each learns to look for something different.
5. **Transformer block.** Attention (*characters communicate*) is followed by a feed-forward network (*each character thinks on its own*). Residual connections (`x + ...`) and LayerNorm keep training stable. Blocks are stacked N times.
6. **Training loop.** The model guesses the next character, the loss measures how wrong it was, `loss.backward()` works out how to adjust every weight, and `optimizer.step()` adjusts them. This repeats thousands of times ("steps").
7. **Generation.** The model predicts probabilities for the next character, samples one, appends it, and repeats.

```
text -> token ids -> token + position embeddings -> [Block x N] -> LayerNorm -> Linear -> next-char probabilities
                                                       |
                                     MultiHeadAttention (Head x n_head) + FeedForward
```

## Credits

- Andrej Karpathy, [Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY) / [nanoGPT](https://github.com/karpathy/nanoGPT)
- Dataset: [Tiny Shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt)
