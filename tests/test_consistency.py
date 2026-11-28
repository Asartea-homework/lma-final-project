import torch
from consistency.loss import reversal_permutation, consistency_loss
from consistency.memory import PredictionMemory
from consistency.term import ConsistencyTerm

ORDER = ["BACKWARD_ENTAILMENT", "EQUIVALENCE", "FORWARD_ENTAILMENT", "NEGATIVE_OTHER"]


def test_permutation():
    assert reversal_permutation(ORDER).tolist() == [2, 1, 0, 3]


def test_loss_low_when_consistent_high_when_not():
    perm = reversal_permutation(ORDER)
    has = torch.ones(1)
    logits = torch.tensor([[-3.0, -3.0, 3.0, -3.0]])        # x says FORWARD
    consistent = torch.tensor([[0.97, 0.01, 0.01, 0.01]])    # partner says BACKWARD
    inconsistent = torch.tensor([[0.01, 0.01, 0.97, 0.01]])  # partner says FORWARD too
    good = consistency_loss(logits, consistent, perm, has).item()
    bad = consistency_loss(logits, inconsistent, perm, has).item()
    assert good < 0.1
    assert bad > 1.0


def test_gradient_flows_to_current_prediction():
    perm = reversal_permutation(ORDER)
    logits = torch.zeros(2, 4, requires_grad=True)
    consistency_loss(logits, torch.full((2, 4), 0.25), perm, torch.ones(2)).backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_no_partner_gives_zero_loss():
    perm = reversal_permutation(ORDER)
    logits = torch.randn(3, 4, requires_grad=True)
    loss = consistency_loss(logits, torch.zeros(3, 4), perm, torch.zeros(3))
    assert loss.item() == 0.0


def test_zero_probability_targets_are_finite():
    perm = reversal_permutation(ORDER)
    partner = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    assert torch.isfinite(consistency_loss(torch.randn(1, 4), partner, perm, torch.ones(1)))


def test_memory_roundtrip():
    mem = PredictionMemory(4)
    mem.update(torch.tensor([5]), torch.tensor([[0.1, 0.2, 0.3, 0.4]]))
    probs, mask = mem.lookup(torch.tensor([5, 7, -1]))
    assert mask.tolist() == [1.0, 0.0, 0.0]
    assert torch.allclose(probs[0], torch.tensor([0.1, 0.2, 0.3, 0.4]))


def test_term_zero_lambda_and_memory_fill():
    t = ConsistencyTerm(ORDER, lam=0.0, warmup_steps=1, log_every=0)
    logits = torch.randn(2, 4)
    idx, partner = torch.tensor([0, 1]), torch.tensor([1, 0])
    assert t(logits, idx, partner).item() == 0.0     # nothing stored yet
    assert t.memory.seen[:2].all()                   # but now it is
    assert t(logits, idx, partner).item() == 0.0     # lam = 0
    t.lam = 1.0
    assert t(logits, idx, partner).item() >= 0.0

def test_memory_lookup_all_minus_one_on_empty_memory():
    mem = PredictionMemory(4)
    probs, mask = mem.lookup(torch.tensor([-1, -1]))
    assert mask.tolist() == [0.0, 0.0]