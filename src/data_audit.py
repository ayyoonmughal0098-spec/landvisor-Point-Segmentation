import os
import glob
import logging
import cv2
import yaml
import numpy as np
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


def collect_split_files(root_dir: str, domains: list):
    imgs, masks = [], []
    for d in domains:
        imgs.extend(sorted(glob.glob(os.path.join(root_dir, d, "images_png", "*.*"))))
        masks.extend(sorted(glob.glob(os.path.join(root_dir, d, "masks_png", "*.*"))))
    return imgs, masks


def run_audit(config_path: str = "configs/config.yaml") -> None:
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    domains = cfg["data"]["domains"]
    train_imgs, train_masks = collect_split_files(cfg["data"]["train_root"], domains)
    val_imgs, val_masks = collect_split_files(cfg["data"]["val_root"], domains)

    if not train_imgs or len(train_imgs) != len(train_masks):
        raise ValueError(f"Train mismatch: {len(train_imgs)} images vs {len(train_masks)} masks.")
    if not val_imgs or len(val_imgs) != len(val_masks):
        raise ValueError(f"Val mismatch: {len(val_imgs)} images vs {len(val_masks)} masks.")

    logger.info(f"Domains: {domains}")
    logger.info(f"Train set: {len(train_imgs)} pairs | Val set: {len(val_imgs)} pairs")

    sample_img = cv2.cvtColor(cv2.imread(train_imgs[0]), cv2.COLOR_BGR2RGB)
    sample_mask = cv2.imread(train_masks[0], cv2.IMREAD_UNCHANGED)
    logger.info(f"Image Shape: {sample_img.shape} | Mask Shape: {sample_mask.shape}")

    unique_vals = np.unique(
        np.concatenate([cv2.imread(p, cv2.IMREAD_UNCHANGED).ravel() for p in train_masks[:50]])
    )
    logger.info(f"Unique Mask Values Found: {unique_vals.tolist()}")

    os.makedirs(cfg["outputs"]["figures_dir"], exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(sample_img)
    axes[0].set_title("LoveDA Sample Image")
    axes[1].imshow(sample_mask, cmap="tab10")
    axes[1].set_title("Ground Truth Mask")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(cfg["outputs"]["figures_dir"], "01_data_audit.png"), dpi=300)
    plt.close()
    logger.info("Saved outputs/figures/01_data_audit.png")


if __name__ == "__main__":
    run_audit()
