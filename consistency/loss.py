import torch
import torch.nn.functional as F

SWAP = {"FORWARD_ENTAILMENT": "BACKWARD_ENTAILMENT",
        "BACKWARD_ENTAILMENT": "FORWARD_ENTAILMENT"}


def reversal_permutation(label_order):
    """label_order: label strings in the order of the model's output units.
    Returns perm such that partner_probs[:, perm] expresses the partner's
    distribution in the labels of the original item."""

    # Create a dictionary that assigns each label its position (index).
    # Example: {"FORWARD_ENTAILMENT": 0, "BACKWARD_ENTAILMENT": 1}
    idx = {label: i for i, label in enumerate(label_order)}

    # For each label, find its opposite (if it has one).
    # If the label is not in SWAP, it maps to itself.
    return torch.tensor([idx[SWAP.get(label, label)] for label in label_order])


def consistency_loss(logits, partner_probs, perm, has_partner):
    """logits: (B, L) current outputs.
    partner_probs: (B, L) stored probabilities of the partner (no gradient).
    has_partner: (B,) float tensor, 1.0 where a partner prediction exists."""

    # Convert the model's raw predictions into log-probabilities.
    log_p = F.log_softmax(logits, dim=-1)

    # Rearrange the partner's probabilities so that its label meanings match those of the current item.
    target = partner_probs[:, perm]

    # Measure how different the current model's predictions are from the partner's adjusted probabilities.
    # sum(-1) adds up the divergence across all labels for each item.
    kl = F.kl_div(log_p, target, reduction="none").sum(-1)

    # Items without a partner (value 0) contribute nothing.
    # Items with a partner (value 1) contribute their full loss.
    # Divide by the number of items that have partners to get an average.
    return (kl * has_partner).sum() / has_partner.sum().clamp(min=1.0)