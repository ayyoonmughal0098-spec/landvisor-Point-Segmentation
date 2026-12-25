import numpy as np
import torch


def compute_segmentation_metrics(preds: torch.Tensor, targets: torch.Tensor, num_classes: int = 8) -> dict:
    """
    Valid LoveDA classes (1 se 7 tak, 0=ignore ko chor kar) par Mean IoU (mIoU)
    aur Pixel Accuracy calculate karta hai.
    """
    valid_mask = (targets > 0)
    if valid_mask.sum() == 0:
        return {"miou": 0.0, "pixel_acc": 0.0}

    preds_valid = preds[valid_mask]
    targets_valid = targets[valid_mask]

    pixel_acc = (preds_valid == targets_valid).float().mean().item()
    ious = []
    for cls in range(1, num_classes):
        pred_inds = (preds_valid == cls)
        target_inds = (targets_valid == cls)
        intersection = (pred_inds & target_inds).sum().item()
        union = (pred_inds | target_inds).sum().item()
        if union > 0:
            ious.append(intersection / union)

    miou = float(np.mean(ious)) if ious else 0.0
    return {"miou": miou, "pixel_acc": pixel_acc}
