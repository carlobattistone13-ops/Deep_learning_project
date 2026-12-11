from part3_captioning.captioning.tokenizer import EOS, PAD, BOS, tokenize
from part3_captioning.captioning.decoding import greedy_decode, beam_search


def ids_to_words(ids, word_to_nr, number_to_word):
    words = []
    for id in ids:
        if id == word_to_nr[EOS]:
            break
        elif id == word_to_nr[PAD] or id == word_to_nr[BOS]:
            continue
        else:
            words.append(number_to_word[id])
    return words

def generate_captions(model, image_loader, word_to_nr, max_len=20):
    number_to_word = {number: word for word, number in word_to_nr.items()}
    device = next(model.parameters()).device
    captions = []
    for images, _ in image_loader:
        images = images.to(device)
        tensor = greedy_decode(model, images, word_to_nr[BOS], word_to_nr[EOS], max_len=max_len)
        for x in tensor.tolist():
            captions.append(ids_to_words(x, word_to_nr, number_to_word))

    return captions

def reference_tokens(data, split):
    result = []
    for captions in data[split]["captions"]:
        tokens = []
        for caption in captions:
            tokens.append(tokenize(caption))
        result.append(tokens)
    return result

def generate_captions_beam(model, image_loader, word_to_nr, beam_size, normalize):
    number_to_word = {number: word for word, number in word_to_nr.items()}
    device = next(model.parameters()).device
    captions = []
    for images, _ in image_loader:
        images = images.to(device)
        for image in images:
            ids = beam_search(model, image, word_to_nr[BOS], word_to_nr[EOS], beam_size, normalize=normalize)
            captions.append(ids_to_words(ids, word_to_nr, number_to_word))

    return captions

