"""Differentiable auxiliary losses used by IntentDiT training."""

import torch
import torch.nn.functional as F

from utils.metric import CLASS_INDEX_TO_NAME, _parse_prompt_counts
from utils.util import box_cxcywh_to_xyxy, box_iou, finalize


def layout_expected_counts(layout_pred, num_class):
    """Return differentiable expected counts for non-padding classes.

    ``num_class`` includes class 0 (the padding/no-element class), so the
    returned tensor has shape ``[B, num_class - 1]``.
    """
    class_prob = torch.softmax(layout_pred[:, :, :num_class], dim=-1)
    return class_prob[:, :, 1:].sum(dim=1)


def expected_counts_from_prompts(prompt_texts, num_class, device):
    """Parse requested counts for the non-padding classes."""
    names = [CLASS_INDEX_TO_NAME.get(i, f"Class{i}") for i in range(1, num_class)]
    rows = []
    for prompt in prompt_texts:
        parsed = _parse_prompt_counts(prompt or "")
        rows.append([parsed.get(name, 0) for name in names])
    return torch.tensor(rows, dtype=torch.float32, device=device)


def loss_count(layout_pred, prompt_texts, num_class, device):
    """MSE between differentiable expected and prompt-requested counts."""
    if not prompt_texts or num_class <= 1:
        return torch.tensor(0.0, device=device)
    pred_counts = layout_expected_counts(layout_pred, num_class)
    target_counts = expected_counts_from_prompts(prompt_texts, num_class, device)
    return F.mse_loss(pred_counts, target_counts)


def loss_place(layout_pred, placement_box, num_class, device, row_mask=None,
               matching='best', return_parts=False):
    """One minus mean matched IoU between predicted and placement boxes.

    Placement boxes come from connected density regions and do not have a
    guaranteed one-to-one slot ordering with layout tokens.

    matching='best' (default, paper Eq. 6): each valid predicted box is matched
    to its best placement region by IoU; several boxes may claim one region.
    matching='hungarian': one-to-one assignment maximizing total IoU
    (scipy linear_sum_assignment on the detached IoU matrix); boxes left
    without a region receive no placement term, and the mean runs over the
    matched pairs.

    row_mask ([B, N] bool, optional) keeps only the selected layout rows, e.g.
    the rows whose position the prompt leaves open (element-wise gate).

    With return_parts=True, returns (sum of matched IoUs, number of matched
    boxes) instead of the loss, so callers can rescale the batch mean.
    """
    zero = torch.tensor(0.0, device=device)
    if placement_box is None or layout_pred is None:
        return (zero, 0) if return_parts else zero
    bbox, label, _ = finalize(layout_pred, num_class)
    valid = label.squeeze(-1) != 0
    if row_mask is not None:
        valid = valid & row_mask.to(valid.device)
    if valid.sum() == 0:
        return (zero, 0) if return_parts else zero

    placement_01 = (placement_box / 2.0 + 0.5).clamp(0.0, 1.0)
    placement_valid = (placement_01[..., 2] > 1e-6) & (placement_01[..., 3] > 1e-6)
    bbox_xyxy = box_cxcywh_to_xyxy(bbox)
    placement_xyxy = box_cxcywh_to_xyxy(placement_01)

    matched_ious = []
    for batch_idx in range(layout_pred.shape[0]):
        pred = bbox_xyxy[batch_idx][valid[batch_idx]]
        target = placement_xyxy[batch_idx][placement_valid[batch_idx]]
        if pred.numel() == 0 or target.numel() == 0:
            continue
        iou, _ = box_iou(pred, target)
        if matching == 'hungarian':
            from scipy.optimize import linear_sum_assignment
            rows, cols = linear_sum_assignment(-iou.detach().float().cpu().numpy())
            rows = torch.as_tensor(rows, device=iou.device, dtype=torch.long)
            cols = torch.as_tensor(cols, device=iou.device, dtype=torch.long)
            matched_ious.append(iou[rows, cols])
        elif matching == 'best':
            matched_ious.append(iou.max(dim=1).values)
        else:
            raise ValueError(f"unknown placement matching: {matching}")

    if not matched_ious:
        return (zero, 0) if return_parts else zero
    matched = torch.cat(matched_ious)
    if return_parts:
        return matched.sum(), int(matched.numel())
    return (1.0 - matched.mean()).clamp(min=0.0)
