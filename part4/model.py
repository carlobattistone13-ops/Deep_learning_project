"""Section 5 of the notebook: the model of Q4.1.

image -> CNN -> 8x8 grid -> 64 image tokens (B, 64, d) ---------------------------------> keys / values
caption ids -> word emb. + position emb. -> [decoder block] x L -> LayerNorm -> Linear -> logits (B, T, V)

5.1 CNNGrid: three CNN stages [conv 3x3 - BatchNorm - ReLU] x 2 + max-pool (32, 64, 128 channels), 64x64 -> 8x8, as in
    Q2.5 but without global average pooling; a 1x1 convolution maps 128 channels to D_MODEL; the 8x8 map is flattened
    into 64 tokens (cell (r, c) -> token 8r + c) and a learned position embedding per grid cell is added.
5.2 DecoderBlock, written by hand (only nn.MultiheadAttention is used): masked (causal) self-attention, cross-attention
    from the words to the 64 image tokens, MLP (d -> 4d -> GELU -> d); each sub-layer is used as
    x = x + Dropout(SubLayer(LayerNorm(x))) (pre-LayerNorm, as in GPT-2).
5.3 TransformerCaptioner: word + position embeddings, L blocks, final LayerNorm, output layer tied to the word embedding
    (weight tying); GPT-2 initialisation (N(0, 0.02^2), residual projections scaled by 1/sqrt(2L)).
Run it directly for the sanity checks (parameter counts, causal mask, loss at initialisation close to ln V):
    python model.py
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import device
from data_prep import MAX_LEN, V, PAD, train_loader
from train import count_parameters

# ---- 5.1 Image encoder: from an image to 64 "image tokens" ----
D_MODEL = 256

class CNNGrid(nn.Module):
    # 64x64x3 image -> 8x8 grid of d-dim vectors = 64 image tokens

    def __init__(self, d, channels=(32, 64, 128)):
        super().__init__()
        layers, c_in = [], 3
        for c in channels:
            layers += [nn.Conv2d(c_in, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU(),
                       nn.Conv2d(c, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU(),
                       nn.MaxPool2d(2)]
            c_in = c
        self.body = nn.Sequential(*layers)
        self.proj = nn.Conv2d(c_in, d, kernel_size=1)
        self.pos = nn.Parameter(torch.randn(1, 64, d) * 0.02)
        self.ln = nn.LayerNorm(d)

    def forward(self, x):                   # x: (B, 3, 64, 64)
        f = self.proj(self.body(x))         # (B, d, 8, 8)
        f = f.flatten(2).transpose(1, 2)    # (B, 64, d)
        return self.ln(f + self.pos)


# ---- 5.2 One decoder block (written by hand) ----
class DecoderBlock(nn.Module):
    # Three sub-layers, each used as  x = x + Dropout(SubLayer(LayerNorm(x))):
    #   1. masked self-attention  (each word looks at the previous words)
    #   2. cross-attention        (each word looks at the 64 image tokens)
    #   3. feed-forward network   (each word is processed on its own)

    def __init__(self, d, n_heads, dropout):
        super().__init__()

        # --- sub-layer 1: masked (causal) self-attention ---
        self.ln1 = nn.LayerNorm(d)                  # normalises each word vector before attention (pre-LN, as in GPT-2)
        self.self_attn = nn.MultiheadAttention(     # Q, K, V projections + softmax(QK^T / sqrt(d_k)) V + output projection
            d, n_heads,                             # d = 256 split into n_heads = 4 heads of 64 dims each
            dropout=dropout,                        # dropout on the attention weights
            batch_first=True)                       # tensors are (batch, sequence, features)

        # --- sub-layer 2: cross-attention to the image ---
        self.ln2 = nn.LayerNorm(d)                  # normalises the word vectors (the queries) before cross-attention
        self.cross_attn = nn.MultiheadAttention(    # same module, but queries = words, keys/values = image tokens
            d, n_heads, dropout=dropout, batch_first=True)

        # --- sub-layer 3: position-wise feed-forward network (FFN / "MLP") ---
        self.ln3 = nn.LayerNorm(d)                  # normalises before the FFN
        self.mlp = nn.Sequential(
            nn.Linear(d, 4 * d),                    # expand 256 -> 1024: many feature detectors
            nn.GELU(),                              # nonlinearity (smooth ReLU, as in GPT-2); attention alone is linear in the values
            nn.Linear(4 * d, d))                    # project back 1024 -> 256 so the result can be added to x

        self.drop = nn.Dropout(dropout)             # dropout on the output of each sub-layer, before the residual addition

    def forward(self, x, memory, causal_mask, need_weights=False):
        # x:           (B, T, d)  one vector per caption position (word + position embedding, or previous block's output)
        # memory:      (B, 64, d) the 64 image tokens from the CNN (the same for every block)
        # causal_mask: (T, T) bool, True above the diagonal = "position t may not look at positions > t"
        # need_weights: return the cross-attention weights (only for the attention plots)

        # 1. masked self-attention: each word gathers context from itself and the earlier words
        h = self.ln1(x)                             # pre-LN: normalise, but keep x unchanged for the residual
        a, _ = self.self_attn(h, h, h,              # query = key = value = the (normalised) words -> "self"-attention
                              attn_mask=causal_mask,    # masked scores are set to -inf -> weight 0 after the softmax
                              need_weights=False)   # we never need these weights (and skipping them is faster)
        x = x + self.drop(a)                        # residual: add the result as a correction to x

        # 2. cross-attention: each word gathers information from the image regions it needs
        h = self.ln2(x)                             # normalise the updated words (they become the queries)
        a, w = self.cross_attn(h, memory, memory,   # query = words, key = value = image tokens
                               need_weights=need_weights,      # weights only when we plot them
                               average_attn_weights=False)     # keep one map per head: w is (B, heads, T, 64)
        x = x + self.drop(a)                        # residual

        # 3. feed-forward network: process what was gathered, at each position independently
        x = x + self.drop(self.mlp(self.ln3(x)))    # same MLP weights for every position (like a 1x1 convolution)

        return x, w                                 # x: (B, T, d) refined word vectors; w: (B, heads, T, 64) or None


# ---- 5.3 The full captioner ----
class TransformerCaptioner(nn.Module):

    def __init__(self, vocab_size, d=256, n_layers=3, n_heads=4, max_len=MAX_LEN, dropout=0.2):
        super().__init__()
        self.encoder = CNNGrid(d)
        self.tok_emb = nn.Embedding(vocab_size, d)
        self.pos_emb = nn.Embedding(max_len, d)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([DecoderBlock(d, n_heads, dropout) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)

        for m in [self.tok_emb, self.pos_emb, self.blocks, self.head]:
            m.apply(self._init)
        for blk in self.blocks:
            for p in [blk.self_attn.out_proj.weight, blk.cross_attn.out_proj.weight, blk.mlp[2].weight]:
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * n_layers))
        self.head.weight = self.tok_emb.weight          # weight tying

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)
        if isinstance(m, nn.MultiheadAttention):
            nn.init.normal_(m.in_proj_weight, 0.0, 0.02)
            nn.init.zeros_(m.in_proj_bias)

    def decode(self, tokens, memory, need_weights=False):
        # tokens (B, T), memory (B, 64, d) -> logits (B, T, V), list of cross-attention weights per block
        T = tokens.size(1)
        pos = torch.arange(T, device=tokens.device)
        x = self.drop(self.tok_emb(tokens) + self.pos_emb(pos))
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=tokens.device), diagonal=1)
        attns = []
        for blk in self.blocks:
            x, w = blk(x, memory, causal, need_weights)
            attns.append(w)
        return self.head(self.ln_f(x)), attns

    def forward(self, images, tokens):
        return self.decode(tokens, self.encoder(images))[0]


if __name__ == "__main__":
    images, captions = next(iter(train_loader))
    enc = CNNGrid(D_MODEL).to(device)
    with torch.no_grad():
        print("CNN encoder parameters:", count_parameters(enc), "| output", tuple(enc(images.to(device)).shape))
    del enc

    m = TransformerCaptioner(V).to(device)
    n_all, n_enc = count_parameters(m), count_parameters(m.encoder)
    print(f"parameters: total {n_all:,} | CNN encoder {n_enc:,} | decoder {n_all - n_enc:,}")
    print("causal mask for T = 5 (1 = may not attend):\n", torch.triu(torch.ones(5, 5, dtype=torch.long), diagonal=1))
    with torch.no_grad():
        m.eval()
        x, y = images.to(device), captions.to(device)
        logits = m(x, y[:, :-1])
        l0 = F.cross_entropy(logits.reshape(-1, V), y[:, 1:].reshape(-1), ignore_index=PAD)
    print(f"logits {tuple(logits.shape)} | loss at initialisation {l0.item():.3f} vs ln V = {math.log(V):.3f}")
    del m
