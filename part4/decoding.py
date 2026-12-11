"""Section 7 of the notebook: decoding.

At generation time we start from <bos>, run the model, choose the next word, append it and repeat until <eos> or MAX_LEN
tokens; <pad> and <bos> are never allowed as outputs.
  * greedy_decode: the most probable word at each step, for a whole batch (no key/value cache); with return_attn=True it
    also returns the cross-attention of the last block for every generated word (used for the attention plots);
  * beam_decode: keeps the `beam` best prefixes; finished captions ranked by log-probability / length (as in Q3.4);
  * generate: one caption (list of words) per image of a loader, in dataset order.
"""
import torch
import torch.nn.functional as F

from config import device
from data_prep import MAX_LEN, V, PAD, BOS, EOS, decode


@torch.no_grad()
def greedy_decode(model, images, return_attn=False):
    memory = model.encoder(images)
    B = images.size(0)
    seq = torch.full((B, 1), BOS, dtype=torch.long, device=images.device)
    done = torch.zeros(B, dtype=torch.bool, device=images.device)
    attn_steps = []
    for _ in range(MAX_LEN - 1):
        logits, attns = model.decode(seq, memory, need_weights=return_attn)
        logits = logits[:, -1]
        logits[:, PAD] = logits[:, BOS] = -float("inf")
        nxt = logits.argmax(-1)
        nxt[done] = PAD                                     # finished captions are padded
        if return_attn:
            attn_steps.append(attns[-1][:, :, -1].cpu())    # last block, last position: (B, heads, 64)
        seq = torch.cat([seq, nxt[:, None]], dim=1)
        done |= nxt == EOS
        if done.all():
            break
    return (seq, attn_steps) if return_attn else seq


@torch.no_grad()
def beam_decode(model, image, beam=3, length_norm=True):
    memory = model.encoder(image[None])
    beams, finished = [([BOS], 0.0)], []
    for _ in range(MAX_LEN - 1):
        seqs = torch.tensor([b[0] for b in beams], device=image.device)
        logits, _ = model.decode(seqs, memory.expand(len(beams), -1, -1))
        logp = F.log_softmax(logits[:, -1], dim=-1)
        logp[:, PAD] = logp[:, BOS] = -float("inf")
        scores = torch.tensor([b[1] for b in beams], device=image.device)[:, None] + logp
        top_s, top_i = scores.view(-1).topk(2 * beam)
        new = []
        for s, idx in zip(top_s.tolist(), top_i.tolist()):
            b, w = divmod(idx, V)
            cand = (beams[b][0] + [w], s)
            (finished if w == EOS else new).append(cand)
            if len(new) == beam:
                break
        beams = new
        if len(finished) >= beam or not beams:
            break
    pool = finished or beams
    key = (lambda c: c[1] / (len(c[0]) - 1)) if length_norm else (lambda c: c[1])
    return max(pool, key=key)[0]


def generate(model, img_loader, beam=1):
    # list of generated captions (lists of words), one per image, in dataset order
    model.eval()
    out = []
    for images, _ in img_loader:
        images = images.to(device)
        if beam == 1:
            out += [decode(s[1:]) for s in greedy_decode(model, images).tolist()]
        else:
            out += [decode(beam_decode(model, img, beam)[1:]) for img in images]
    return out
