import os
import json
import logging
import yaml
import numpy as np
import matplotlib.pyplot as plt

import torch
from torch.utils.data import DataLoader, Subset
import segmentation_models_pytorch as smp

from src.dataset import collect_loveda_files, LoveDAPointDataset, simulate_point_mask
from src.losses import PartialFocalCELoss
from src.metrics import compute_segmentation_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def predict_with_tta(model: torch.nn.Module, images: torch.Tensor) -> torch.Tensor:
    """Test-Time Augmentation (Amplification): original + horizontal flip + vertical flip ka average."""
    probs = torch.softmax(model(images), dim=1)
    probs_h = torch.flip(torch.softmax(model(torch.flip(images, dims=[3])), dim=1), dims=[3])
    probs_v = torch.flip(torch.softmax(model(torch.flip(images, dims=[2])), dim=1), dims=[2])
    return (probs + probs_h + probs_v) / 3.0


def train_single_run(
    cfg: dict,
    train_loader: DataLoader,
    val_loader: DataLoader,
    sample_ratio: float,
    gamma: float,
    device: torch.device
):
    set_seed(cfg["project"]["seed"])
    num_classes = cfg["data"]["num_classes"]

    model = smp.Unet(
        encoder_name=cfg["model"]["encoder_name"],
        encoder_weights=cfg["model"]["encoder_weights"],
        in_channels=3,
        classes=num_classes
    ).to(device)

    criterion = PartialFocalCELoss(gamma=gamma)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"]
    )

    history = {"train_loss": [], "val_miou": [], "val_acc": []}
    best_miou = 0.0
    run_tag = f"ratio_{sample_ratio}_gamma_{gamma}"
    ckpt_path = os.path.join(cfg["outputs"]["checkpoints_dir"], f"{run_tag}_best.pth")

    for epoch in range(1, cfg["training"]["epochs"] + 1):
        model.train()
        running_loss = 0.0
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            point_mask = simulate_point_mask(masks, sample_ratio=sample_ratio)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, masks, point_mask)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        avg_loss = running_loss / len(train_loader)

        # Full dense masks par validation
        model.eval()
        mious, accs = [], []
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(device), masks.to(device)
                preds = torch.argmax(model(images), dim=1)
                m = compute_segmentation_metrics(preds, masks, num_classes)
                mious.append(m["miou"])
                accs.append(m["pixel_acc"])

        val_miou = float(np.mean(mious))
        val_acc = float(np.mean(accs))
        history["train_loss"].append(avg_loss)
        history["val_miou"].append(val_miou)
        history["val_acc"].append(val_acc)

        if val_miou >= best_miou:
            best_miou = val_miou
            torch.save(model.state_dict(), ckpt_path)

        logger.info(f"[{run_tag}] Epoch {epoch:02d}/{cfg['training']['epochs']} | Loss: {avg_loss:.4f} | Val mIoU: {val_miou:.4f} | Acc: {val_acc:.4f}")

    # Best checkpoint ko Test-Time Augmentation (TTA) ke saath evaluate karein
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    tta_mious = []
    with torch.no_grad():
        for images, masks in val_loader:
            images, masks = images.to(device), masks.to(device)
            preds_tta = torch.argmax(predict_with_tta(model, images), dim=1)
            tta_mious.append(compute_segmentation_metrics(preds_tta, masks, num_classes)["miou"])

    history["best_val_miou"] = best_miou
    history["tta_val_miou"] = float(np.mean(tta_mious))
    logger.info(f"[{run_tag}] Best mIoU: {best_miou:.4f} -> With TTA: {history['tta_val_miou']:.4f}")
    return model, history


def main() -> None:
    with open("configs/config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    for folder in cfg["outputs"].values():
        os.makedirs(folder, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Running experiments on device: {device}")

    train_imgs, train_masks = collect_loveda_files(cfg["data"]["train_root"], cfg["data"]["domains"])
    val_imgs, val_masks = collect_loveda_files(cfg["data"]["val_root"], cfg["data"]["domains"])

    train_ds = LoveDAPointDataset(train_imgs, train_masks, cfg["data"]["image_size"])
    val_ds = LoveDAPointDataset(val_imgs, val_masks, cfg["data"]["image_size"])

    # Stratified-style uniform sampling across Urban + Rural if subset limit is set
    rng = np.random.default_rng(cfg["project"]["seed"])
    if cfg["data"]["max_train_samples"] and cfg["data"]["max_train_samples"] < len(train_ds):
        idx = rng.choice(len(train_ds), size=cfg["data"]["max_train_samples"], replace=False)
        train_ds = Subset(train_ds, idx.tolist())
    if cfg["data"]["max_val_samples"] and cfg["data"]["max_val_samples"] < len(val_ds):
        idx = rng.choice(len(val_ds), size=cfg["data"]["max_val_samples"], replace=False)
        val_ds = Subset(val_ds, idx.tolist())

    logger.info(f"Active Dataset -> Train: {len(train_ds)} images | Val: {len(val_ds)} images")

    train_loader = DataLoader(train_ds, batch_size=cfg["training"]["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg["training"]["batch_size"], shuffle=False)

    all_results = {}
    trained_models = {}

    # Experiment 1: Point Sampling Density (0.1%, 1.0%, 10.0%) with pfCE (gamma=2.0)
    for ratio in cfg["experiments"]["point_ratios"]:
        label = f"Points={ratio*100:.1f}% (pfCE)"
        model, hist = train_single_run(cfg, train_loader, val_loader, sample_ratio=ratio, gamma=2.0, device=device)
        all_results[label] = hist
        trained_models[label] = model

    # Experiment 2: Standard Partial CE (gamma=0.0) vs Partial Focal CE (gamma=2.0) at 1.0% points
    model_pce, hist_pce = train_single_run(cfg, train_loader, val_loader, sample_ratio=0.01, gamma=0.0, device=device)
    all_results["Points=1.0% (Standard pCE)"] = hist_pce
    trained_models["Points=1.0% (Standard pCE)"] = model_pce

    # Save numerical results to JSON
    results_path = os.path.join(cfg["outputs"]["logs_dir"], "experiment_results.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=4)

    # Plot 1: Validation mIoU Curves
    plt.figure(figsize=(9, 5))
    for label, hist in all_results.items():
        plt.plot(range(1, cfg["training"]["epochs"] + 1), hist["val_miou"], marker="o", label=f"{label} (TTA mIoU: {hist['tta_val_miou']:.3f})")
    plt.title("Validation mIoU Across Point Sampling Ratios & Loss Functions (LoveDA)")
    plt.xlabel("Epoch")
    plt.ylabel("Mean IoU (Valid Classes 1-7)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(cfg["outputs"]["figures_dir"], "02_experiment_curves.png"), dpi=300)
    plt.close()

    # Plot 2: Visual Predictions Comparison
    sample_img, sample_gt = val_ds[0]
    inp = sample_img.unsqueeze(0).to(device)
    n_cols = 2 + len(trained_models)
    fig, axes = plt.subplots(1, n_cols, figsize=(4 * n_cols, 4))
    axes[0].imshow(sample_img.permute(1, 2, 0).numpy())
    axes[0].set_title("Input Image")
    axes[1].imshow(sample_gt.numpy(), cmap="tab10", vmin=0, vmax=7)
    axes[1].set_title("Ground Truth")

    for idx, (label, m) in enumerate(trained_models.items()):
        m.eval()
        with torch.no_grad():
            pred = torch.argmax(predict_with_tta(m, inp), dim=1).squeeze(0).cpu().numpy()
        axes[idx + 2].imshow(pred, cmap="tab10", vmin=0, vmax=7)
        axes[idx + 2].set_title(label, fontsize=9)

    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(cfg["outputs"]["figures_dir"], "03_qualitative_predictions.png"), dpi=300)
    plt.close()
    logger.info("All experiments completed! Check outputs/figures/ and outputs/logs/experiment_results.json")


if __name__ == "__main__":
    main()
