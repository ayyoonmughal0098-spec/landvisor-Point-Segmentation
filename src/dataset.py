import os
import glob
from typing import List, Tuple
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def collect_loveda_files(root_dir: str, domains: List[str]) -> Tuple[List[str], List[str]]:
    """Urban aur Rural folders se matching images aur masks ki lists banata hai."""
    imgs, masks = [], []
    for d in domains:
        imgs.extend(sorted(glob.glob(os.path.join(root_dir, d, "images_png", "*.*"))))
        masks.extend(sorted(glob.glob(os.path.join(root_dir, d, "masks_png", "*.*"))))
    return imgs, masks


class LoveDAPointDataset(Dataset):
    def __init__(self, image_paths: List[str], mask_paths: List[str], img_size: int = 256):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.img_size = img_size

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img = cv2.cvtColor(cv2.imread(self.image_paths[idx]), cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.img_size, self.img_size))

        # Nearest-neighbor resize taake class integers (0..7) kharab na hon
        mask = cv2.imread(self.mask_paths[idx], cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)

        img_tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        mask_tensor = torch.from_numpy(mask).long()
        return img_tensor, mask_tensor


def simulate_point_mask(gt_mask: torch.Tensor, sample_ratio: float = 0.01) -> torch.Tensor:
    """
    Sirf valid classes (gt_mask > 0) mein se randomly sparse points sample karta hai.
    1 = labeled point pixel, 0 = unlabeled ya ignore pixel.
    """
    rand_map = torch.rand_like(gt_mask, dtype=torch.float32)
    valid_pixels = (gt_mask > 0)
    return ((rand_map < sample_ratio) & valid_pixels).float()
