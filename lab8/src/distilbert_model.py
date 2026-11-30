"""Pretrained DistilBERT with a four-class head, wrapped for the shared engine."""

import numpy as np
import torch
from torch import nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
from transformers.utils import logging as transformers_logging

from data import LABELS

MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 256  # subword pieces, including [CLS] and [SEP]
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_FRACTION = 0.1
BATCH_SIZE = 32
MAX_EPOCHS = 3
PATIENCE = 1
ENCODE_CHUNK = 1000

# The "newly initialised classifier head" notice is expected; hide it and the bars.
transformers_logging.set_verbosity_error()
transformers_logging.disable_progress_bar()

_tokenizer = None


def tokenizer():
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    return _tokenizer


def encode(texts):
    """Tokenise in chunks and keep only the ids, as compact arrays.

    One call on all 142K test issues keeps several GB of tokenizer records alive,
    which exhausted the machine's memory.
    """
    ids = []
    for start in range(0, len(texts), ENCODE_CHUNK):
        chunk = tokenizer()(list(texts[start:start + ENCODE_CHUNK]),
                            truncation=True, max_length=MAX_LENGTH)["input_ids"]
        ids.extend(np.array(sequence, dtype=np.int32) for sequence in chunk)
    return ids


def pad_id():
    return tokenizer().pad_token_id


class DistilBertClassifier(nn.Module):

    def __init__(self):
        super().__init__()
        self.model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME, num_labels=len(LABELS)).float()

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def make_optimizer(model):
    """AdamW, with no weight decay on biases and layer-norm weights."""
    decay = [p for p in model.parameters() if p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim <= 1]
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": WEIGHT_DECAY},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=LEARNING_RATE,
    )


def make_scheduler(optimizer, total_steps):
    """Linear warm-up, then linear decay to zero."""
    return get_linear_schedule_with_warmup(
        optimizer, int(total_steps * WARMUP_FRACTION), total_steps)
