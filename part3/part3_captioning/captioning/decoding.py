import torch

@torch.no_grad()
def greedy_decode(model, images, bos_id, eos_id, max_len=20):
    model.eval()
    features = model.encoder.features(images)
    hidden = model.decoder.init_hidden_state(features)
    tokens = torch.full((images.size(0),), bos_id, dtype=torch.long, device=images.device)
    generated_words = []
    for _ in range(max_len):
        scores, hidden = model.decoder.step(tokens, hidden)
        tokens = scores.argmax(dim=-1)
        generated_words.append(tokens)

    return torch.stack(generated_words, dim=1)


@torch.no_grad()
def beam_search(model, image, bos_id, eos_id, beam_size, max_len=20, normalize=False):
    model.eval()
    features = model.encoder.features(image.unsqueeze(0))
    hidden = model.decoder.init_hidden_state(features)
    beams = [([bos_id], 0.0, hidden)]
    finished = []

    for _ in range(max_len):
        candidates = []
        for tokens, score, hidden in beams:
            last = torch.tensor([tokens[-1]], device=image.device)
            scores, new_hidden = model.decoder.step(last, hidden)
            log_probs = torch.log_softmax(scores[0], dim=-1)
            top_log_probs, top_ids = log_probs.topk(beam_size)
            for log_prob, word_id in zip(top_log_probs.tolist(), top_ids.tolist()):
                candidates.append((tokens + [word_id], score + log_prob, new_hidden))

        candidates.sort(key=lambda c: c[1], reverse=True)
        beams = []
        for tokens, score, hidden in candidates[:beam_size]:
            if tokens[-1] == eos_id:
                finished.append((tokens, score))
            else:
                beams.append((tokens, score, hidden))

        if len(finished) >= beam_size or not beams:
            break

    if not finished:
        finished = [(tokens, score) for tokens, score, _ in beams]

    if normalize:
        best = max(finished, key=lambda c: c[1] / (len(c[0]) - 1))
    else:
        best = max(finished, key=lambda c: c[1])
    return best[0][1:]