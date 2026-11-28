import pytest
import torch

pytest.importorskip("machamp")   # needs PYTHONPATH=.:machamp-nlp

from machamp.model.classification_decoder import MachampClassificationDecoder
from consistency.decoder import ConsistencyClassificationDecoder

LABELS = ["@@UNKNOWN@@", "BACKWARD_ENTAILMENT", "EQUIVALENCE",
          "FORWARD_ENTAILMENT", "NEGATIVE_OTHER"]


class FakeVocab:
    def __init__(self):
        self.inverse_namespaces = {"nli": LABELS}

    def get_vocab(self, task):
        return {label: i for i, label in enumerate(LABELS)}

    def id2token(self, i, task):
        return LABELS[i]


def row(label, idx, partner):
    return ["id", "pair", "en", "en", "a", "b", label, str(idx), str(partner)]


def batch():
    full_data = [row("FORWARD_ENTAILMENT", 0, 1), row("BACKWARD_ENTAILMENT", 1, 0)]
    gold = torch.tensor([3, 1])
    mlm_out = torch.randn(2, 8, requires_grad=True)
    return mlm_out, gold, full_data


def make(cls, **kw):
    torch.manual_seed(0)
    return cls("nli", FakeVocab(), 8, "cpu", **kw)


def test_lambda_zero_matches_parent():
    parent = make(MachampClassificationDecoder)
    child = make(ConsistencyClassificationDecoder, cons_lambda=0.0)
    parent.train(); child.train()
    torch.manual_seed(1)
    mlm_out, gold, full_data = batch()
    p = parent(mlm_out, None, gold, full_data)["loss"]
    c = child(mlm_out, None, gold, full_data)["loss"]
    assert torch.allclose(p, c)


def test_eval_mode_has_no_consistency_term():
    parent = make(MachampClassificationDecoder)
    child = make(ConsistencyClassificationDecoder, cons_lambda=1.0, cons_warmup_steps=1)
    parent.eval(); child.eval()
    mlm_out, gold, full_data = batch()
    for _ in range(2):
        c = child(mlm_out, None, gold, full_data)["loss"]
    p = parent(mlm_out, None, gold, full_data)["loss"]
    assert torch.allclose(p, c)


def test_training_adds_term_once_partners_are_stored():
    parent = make(MachampClassificationDecoder)
    child = make(ConsistencyClassificationDecoder, cons_lambda=1.0,
                 cons_warmup_steps=1, cons_log_every=0)
    parent.train(); child.train()
    mlm_out, gold, full_data = batch()
    p = parent(mlm_out, None, gold, full_data)["loss"].item()
    first = child(mlm_out, None, gold, full_data)["loss"].item()    # nothing stored yet
    second = child(mlm_out, None, gold, full_data)["loss"]          # partners stored now
    assert abs(first - p) < 1e-5
    assert second.item() > p + 1e-6
    second.backward()
    assert mlm_out.grad is not None and torch.isfinite(mlm_out.grad).all()


def test_rows_without_id_columns_are_ignored():
    parent = make(MachampClassificationDecoder)
    child = make(ConsistencyClassificationDecoder, cons_lambda=1.0, cons_warmup_steps=1)
    parent.train(); child.train()
    mlm_out, gold, _ = batch()
    short = [["id", "pair", "en", "en", "a", "b", "FORWARD_ENTAILMENT"]] * 2
    for _ in range(2):
        c = child(mlm_out, None, gold, short)["loss"]
    p = parent(mlm_out, None, gold, short)["loss"]
    assert torch.allclose(p, c)