import torch
from torch import nn


class Decoder(nn.Module):

    def __init__(self, vocab_size, feature_dim=256, embed_dim=256, hidden_dim=512):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0) # from embedding is why we used min_freq = 5 otherwise would be way bigr.
        self.feature_norm = nn.LayerNorm(feature_dim)
        self.init_hidden = nn.Linear(feature_dim, hidden_dim)
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True)
        self.out = nn.Linear(hidden_dim, vocab_size)

    def init_hidden_state(self, features):
        return torch.tanh(self.init_hidden(self.feature_norm(features))).unsqueeze(0)

    def forward(self, features, captions):
        h0 = self.init_hidden_state(features)
        x = self.embedding(captions)
        outputs, _ = self.gru(x, h0)
        return self.out(outputs)

    def step(self, tokens, hidden):
        x = self.embedding(tokens).unsqueeze(1)
        output, hidden = self.gru(x, hidden)
        return self.out(output.squeeze(1)), hidden


class Captioner(nn.Module):

    def __init__(self, encoder, vocab_size, embed_dim=256, hidden_dim=512):
        super().__init__()
        self.encoder = encoder
        self.decoder = Decoder(vocab_size, encoder.feature_dim, embed_dim, hidden_dim)

    def forward(self, images, captions):
        features = self.encoder.features(images)
        return self.decoder(features, captions)
