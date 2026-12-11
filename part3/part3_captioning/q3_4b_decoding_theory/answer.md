# Q3.4(b) — Decoding theory

The model assigns a caption $y = (y_1, \dots, y_L)$, with $y_L = \texttt{<eos>}$, the probability

$$p(y \mid x) = \prod_{t=1}^{L} p(y_t \mid y_1, \dots, y_{t-1}, x).$$

## (i) Greedy decoding does not always return the most probable caption

Take the vocabulary $\{a, b, \texttt{<eos>}\}$ and a model with

| | $p(a \mid \cdot)$ | $p(b \mid \cdot)$ | $p(\texttt{<eos>} \mid \cdot)$ |
|---|---|---|---|
| first word | 0.6 | 0.4 | 0 |
| after $a$ | 0.3 | 0.3 | 0.4 |
| after $b$ | 0.05 | 0.05 | 0.9 |

Greedy decoding picks $a$ at the first step (0.6 > 0.4) and then $\texttt{<eos>}$ (0.4), returning $(a, \texttt{<eos>})$ with probability $0.6 \cdot 0.4 = 0.24$. Every other caption starting with $a$ is even less likely (at most $0.6 \cdot 0.3 = 0.18$). But $(b, \texttt{<eos>})$ has probability $0.4 \cdot 0.9 = 0.36 > 0.24$.

Greedy decoding maximizes each factor separately, while the caption probability is their product: a slightly less likely first word can lead to much more confident next words. Beam search with beam size 2 keeps $b$ alive after the first step and finds $(b, \texttt{<eos>})$.

## (ii) Prefix probabilities never increase, so exact maximization favours short captions

Extending a prefix by one token multiplies its probability by one more conditional probability:

$$p(y_1, \dots, y_{t+1} \mid x) = p(y_1, \dots, y_t \mid x)\; p(y_{t+1} \mid y_1, \dots, y_t, x) \le p(y_1, \dots, y_t \mid x),$$

since $0 \le p(y_{t+1} \mid y_1, \dots, y_t, x) \le 1$. Equivalently, every token adds a term $\log p(y_t \mid \cdot) \le 0$ to the log-probability.

Each extra word therefore costs a factor smaller than 1, and a long caption must pay it many times. For example, 10 tokens of probability 0.8 each give $0.8^{10} \approx 0.107$, while 3 tokens of probability 0.5 each give $0.5^3 = 0.125$: the short caption wins although the model is less confident about each of its words. Exactly maximizing $p(y \mid x)$ thus rewards ending the caption early. Our experiments show this: with raw scores, a larger beam (a better search for the maximum) gives shorter captions, 10.75 words with beam 1 down to 9.91 with beam 5 (Q3.4(a)).

**Length normalization** ranks finished captions by the average log-probability per token, $\frac{1}{L} \log p(y \mid x)$, instead of the total. The score then measures how confident the model is about each word rather than how many words there are, so a caption is no longer penalized just for being long. In the example above, the long caption scores $\log 0.8 \approx -0.22$ per token and the short one $\log 0.5 \approx -0.69$, so the long caption now wins. In our experiments the normalized captions keep about 10.55 words for beams 3 and 5.
