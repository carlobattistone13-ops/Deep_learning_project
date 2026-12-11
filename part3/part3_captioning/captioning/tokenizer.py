from collections import Counter

PUNCTUATION = '.,!?;:"()'
PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"


def tokenize(sentence):
    sentence = sentence.lower()
    for p in PUNCTUATION:
        sentence = sentence.replace(p, f" {p} ")
    return sentence.split()


def count_words(img_cpt, min_freq=5):
    counts = Counter()
    for cpt_all in img_cpt:
        for cpt in cpt_all:
            for word in tokenize(cpt):
                if word not in counts:
                    counts[word] = 1
                else:
                    counts[word] += 1

    for word, count in counts.most_common():
        if count < min_freq:
            del counts[word]

    return counts

def build_vocab(counts):
    word_to_number = {PAD: 0, BOS: 1, EOS: 2, UNK: 3}

    for word, _ in counts.most_common():
        word_to_number[word] = len(word_to_number)
 
    return word_to_number

def encode(cpt, word_to_number):
    ids = [word_to_number[BOS]]
    for word in tokenize(cpt):
        ids.append(word_to_number.get(word, word_to_number[UNK]))
    ids.append(word_to_number[EOS])
    return ids