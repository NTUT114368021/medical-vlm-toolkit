"""Optional PyTorch helper for causal LM supervision."""

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def answer_only_loss(head, hidden, labels, attention_mask=None, *, chunk_size=32):
    """Mean causal cross-entropy over unmasked answer tokens, not over samples.

    Supply hidden states [batch, length, width], an output head mapping states
    to logits, and unshifted labels [batch, length] with -100 outside answers.
    Only projected answer logits are materialized, in chunks. The head should
    be deterministic and free of side effects because backward recomputes it.
    """
    if hidden.ndim != 3 or hidden.shape[:2] != labels.shape or hidden.size(1) < 2:
        raise ValueError("Hidden and label sequence dimensions must match")
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    targets = labels[:, 1:].to(hidden.device)
    valid = targets != -100
    if attention_mask is not None:
        if attention_mask.shape != labels.shape:
            raise ValueError("Mask and label shapes must match")
        valid = valid & attention_mask[:, 1:].to(device=hidden.device, dtype=torch.bool)
    targets = targets[valid]
    if not targets.numel():
        raise ValueError("No supervised answer tokens")
    states = hidden[:, :-1][valid]

    def summed_loss(x, y):
        return F.cross_entropy(head(x).float(), y, reduction="sum")

    loss = hidden.new_zeros((), dtype=torch.float32)
    for x, y in zip(states.split(chunk_size), targets.split(chunk_size), strict=True):
        if torch.is_grad_enabled():
            loss = loss + checkpoint(summed_loss, x, y, use_reentrant=False)
        else:
            loss = loss + summed_loss(x, y)
    return loss / targets.numel()
