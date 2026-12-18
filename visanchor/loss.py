"""Single-process region supervision for overlapping A/V annotations."""

import numpy as np
import torch
from scipy.ndimage import binary_erosion
from skimage.morphology import skeletonize
from torch.nn import functional as F


def skeleton_targets(target):
    """Build skeletons on CPU after spatial augmentation. Channel 3 marks ignored pixels."""
    masks = target.detach().cpu().numpy() > 0.5
    result = []
    for sample in masks:
        interior = binary_erosion(~sample[3], structure=np.ones((5, 5), dtype=bool))
        result.append([skeletonize(mask & interior) for mask in sample[:3]])
    return torch.from_numpy(np.asarray(result)).to(target.device)


def region_loss(logits, target):
    """Sum BCE over regions per valid pixel and subtract mean batch Dice."""
    valid = 1 - target[:, 3:4].float()
    labels = target[:, :3].float()
    logits = logits.float()
    bce = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    p = logits.sigmoid()
    dims = (0, 2, 3)
    overlap = (p * labels * valid).sum(dims)
    mass = ((p + labels) * valid).sum(dims)
    return (bce * valid).sum() / valid.sum().clamp_min(1) - (
        (2 * overlap + 1e-5) / (mass + 1e-5)
    ).mean()


def refinement_loss(outputs, target, skeleton_weight=0.3, skeletons=None):
    """Combine decoder scales, linearly weighted steps and final Skeleton Recall."""
    final, scales, steps = outputs
    weights = [0.5**i for i in range(len(scales))]
    weights[-1] = 1e-6
    loss = sum(
        w
        * region_loss(
            z, F.interpolate(target.float(), size=z.shape[-2:], mode="nearest-exact")
        )
        for w, z in zip(weights, scales)
    ) / sum(weights)
    denom = len(steps) * (len(steps) + 1) / 2
    loss += sum(i * region_loss(z, target) for i, z in enumerate(steps, 1)) / denom
    if skeleton_weight:
        if skeletons is None:
            skeletons = skeleton_targets(target)
        size = skeletons.sum((-2, -1))
        covered = (final.float().sigmoid() * skeletons).sum((-2, -1))
        missed = 1 - (covered + 1e-5) / (size + 1e-5)
        loss += skeleton_weight * missed.sum() / (size > 0).sum().clamp_min(1)
    return loss
