"""Inference-time position constraint: a baseline for spatial-token substitution.

At every DDIM step the clean-layout estimate x0 is projected onto the requested
positions: each requested (class, grid cell) is assigned to one layout row by a
one-to-one matching, the row's class is set to the requested class and its box
centre is clipped into the requested cell (width and height are kept). The
sampler then continues from the projected estimate. No weights change, so the
constraint can be added to any trained model.
"""

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from cgbdm.text_spatial import POSITION_REGIONS, REGION_H, REGION_W, get_class_map, parse_positions_from_prompt

Request = Tuple[int, str]  # (class index, 1-based; cell name)


def requests_from_prompt(prompt: Optional[str], num_class: int) -> List[Request]:
    """Requested (class, cell) pairs read by the same parser as the substitution."""
    class_map = get_class_map(num_class)
    requests: List[Request] = []
    for class_name, cells in parse_positions_from_prompt(prompt or "").items():
        class_idx = class_map.get(class_name)
        if class_idx is None or class_idx >= num_class:
            continue
        requests.extend((class_idx, cell) for cell in cells)
    return requests


def _cell_bounds(cell: str) -> Tuple[float, float, float, float]:
    cx, cy = POSITION_REGIONS[cell]
    return cx - REGION_W / 2, cx + REGION_W / 2, cy - REGION_H / 2, cy + REGION_H / 2


class PositionProjection:
    """Callable x0 hook for ``ddim_sample_step``.

    ``requests`` holds one list of (class, cell) pairs per sample; samples with
    an empty list are left unchanged.  ``margin`` keeps projected centres
    strictly inside the cell (in normalized canvas units).
    """

    def __init__(self, requests: Sequence[Sequence[Request]], num_class: int,
                 class_mismatch_cost: float = 1.0, margin: float = 0.01):
        self.requests = [list(r) for r in requests]
        self.num_class = num_class
        self.class_mismatch_cost = class_mismatch_cost
        self.margin = margin

    def __call__(self, x0: torch.Tensor) -> torch.Tensor:
        x0 = x0.clone()
        nc = self.num_class
        labels = torch.argmax(x0[:, :, :nc], dim=-1).cpu().numpy()
        centres = (x0[:, :, nc:nc + 2].clamp(-1, 1) / 2 + 0.5).detach().float().cpu().numpy()
        for b, reqs in enumerate(self.requests):
            if not reqs:
                continue
            n_rows = x0.shape[1]
            cost = np.zeros((n_rows, len(reqs)), dtype=np.float64)
            for j, (cls, cell) in enumerate(reqs):
                tx, ty = POSITION_REGIONS[cell]
                cost[:, j] = np.hypot(centres[b, :, 0] - tx, centres[b, :, 1] - ty)
                cost[:, j] += self.class_mismatch_cost * (labels[b] != cls)
            rows, cols = linear_sum_assignment(cost)
            for row, j in zip(rows, cols):
                cls, cell = reqs[j]
                x_lo, x_hi, y_lo, y_hi = _cell_bounds(cell)
                one_hot = torch.zeros(nc, dtype=x0.dtype, device=x0.device)
                one_hot[cls] = 1.0
                x0[b, row, :nc] = one_hot
                cx = float(np.clip(centres[b, row, 0], x_lo + self.margin, x_hi - self.margin))
                cy = float(np.clip(centres[b, row, 1], y_lo + self.margin, y_hi - self.margin))
                x0[b, row, nc] = 2 * cx - 1
                x0[b, row, nc + 1] = 2 * cy - 1
        return x0
