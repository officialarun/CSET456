"""Word-level vocabulary and bidirectional LSTM classifier."""

import re
from collections import Counter

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from data import LABELS

VOCAB_SIZE = 30_000
MIN_FREQUENCY = 2
MAX_LENGTH = 256
PAD_ID, UNKNOWN_ID = 0, 1
EMBEDDING_DIM = 128
HIDDEN_DIM = 256
LAYERS = 2
DROPOUT = 0.3
LEARNING_RATE = 1e-3
BATCH_SIZE = 64
MAX_EPOCHS = 10
PATIENCE = 2

# A word, or a run of punctuation such as ``` or ** (common in Markdown issues).
TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]+")


def tokenize(text):
    return TOKEN_PATTERN.findall(text.lower())[:MAX_LENGTH]


class Vocabulary:
    """Built from the training set in use, never from validation or test text."""

    def __init__(self, texts):
        counts = Counter(token for text in texts for token in tokenize(text))
        common = [t for t, c in counts.most_common(VOCAB_SIZE - 2) if c >= MIN_FREQUENCY]
        self.index = {token: i + 2 for i, token in enumerate(common)}

    def __len__(self):
        return len(self.index) + 2

    def encode(self, texts):
        return [[self.index.get(t, UNKNOWN_ID) for t in tokenize(text)] or [UNKNOWN_ID]
                for text in texts]


class LSTMClassifier(nn.Module):

    def __init__(self, vocabulary_size):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, EMBEDDING_DIM, padding_idx=PAD_ID)
        nn.init.uniform_(self.embedding.weight, -0.1, 0.1)
        with torch.no_grad():
            self.embedding.weight[PAD_ID].zero_()
        self.lstm = nn.LSTM(EMBEDDING_DIM, HIDDEN_DIM, LAYERS, batch_first=True,
                            bidirectional=True, dropout=DROPOUT)
        self.dropout = nn.Dropout(DROPOUT)
        # Mean and max pooling of both directions.
        self.head = nn.Linear(HIDDEN_DIM * 4, len(LABELS))

    def forward(self, input_ids, attention_mask):
        lengths = attention_mask.sum(dim=1).cpu()
        embedded = self.dropout(self.embedding(input_ids))
        packed = pack_padded_sequence(embedded, lengths, batch_first=True, enforce_sorted=False)
        output, _ = pad_packed_sequence(self.lstm(packed)[0], batch_first=True,
                                        total_length=input_ids.size(1))
        mask = attention_mask.unsqueeze(-1)
        mean = (output * mask).sum(dim=1) / mask.sum(dim=1)
        maximum = output.masked_fill(mask == 0, torch.finfo(output.dtype).min).max(dim=1).values
        return self.head(self.dropout(torch.cat([mean, maximum], dim=1)))
