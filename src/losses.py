import torch
import torch.nn as nn
import torch.nn.functional as F


class PartialFocalCELoss(nn.Module):
    """
    Partial Focal Cross-Entropy Loss (pfCE):
        pfCE = sum(FocalLoss(pred, GT) * MASK_labeled) / sum(MASK_labeled)
    gamma=0.0 par standard Partial CE banta hai, aur gamma=2.0 par Partial Focal CE.
    """
    def __init__(self, gamma: float = 2.0, eps: float = 1e-6):
        super().__init__()
        self.gamma = gamma
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, labeled_mask: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        focal_loss = ((1.0 - pt) ** self.gamma) * ce_loss
        masked_loss = focal_loss * labeled_mask.float()
        return masked_loss.sum() / (labeled_mask.sum() + self.eps)
