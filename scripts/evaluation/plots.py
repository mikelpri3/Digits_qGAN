# Code for plots

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import torch
import json

from scripts.models.classical_generator import create_classical_generator, load_config
from scripts.models.quantum_generator import (
    build_estimator_from_config,
    create_quantum_generator,
)

def plot_original_vs_reconstructed(original_img, reconstructed_img, image_id=None, save_path=None):
    """
    Plots an original image side by side with its patch-reconstructed version.
    """
    suffix = f" (ID: {image_id})" if image_id is not None else ""

    fig, axes = plt.subplots(1, 2, figsize=(5, 2.8))
    axes[0].imshow(original_img, cmap="gray", vmin=-1.0, vmax=1.0)
    axes[0].set_title(f"Original{suffix}")
    axes[0].axis("off")

    axes[1].imshow(reconstructed_img, cmap="gray", vmin=-1.0, vmax=1.0)
    axes[1].set_title(f"Reconstructed{suffix}")
    axes[1].axis("off")

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()

    
def plot_sample_progression(
    exp_dir,
    epochs=(1, 20, 40, 100, 200),
    seed=42,
    label=None,
    vmin=-1.0,
    vmax=1.0,
    title=None,
    save_path=None,
):
    """
    Loads saved generator checkpoints for the given epochs and plots
    1 generated image per epoch using a single fixed latent vector z.
    """
    exp_dir = Path(exp_dir)
    g_cfg = load_config(exp_dir / "generator_config.yaml")
    model_cfg = g_cfg["model"]

    # Auto-detect classical vs quantum generator from generator_config.yaml
    if "num_layers" in model_cfg:
        estimator = build_estimator_from_config(g_cfg.get("backend"))
        generator = create_quantum_generator(**model_cfg, estimator=estimator)
    else:
        generator = create_classical_generator(**model_cfg)

    generator.eval()

    # Single fixed latent vector z: shape (1, latent_dim)
    rng = torch.Generator().manual_seed(seed)
    z = torch.randn(1, model_cfg["latent_dim"], generator=rng)

    if model_cfg.get("conditional", False):
        cls_idx = 0 if label is None else int(label)
        labels_tensor = torch.tensor([cls_idx], dtype=torch.long)
    else:
        labels_tensor = None

    epochs = list(epochs)
    fig, axes = plt.subplots(1, len(epochs), figsize=(2.4 * len(epochs), 2.8))
    if len(epochs) == 1:
        axes = [axes]

    for ax, ep in zip(axes, epochs):
        ckpt_path = exp_dir / "checkpoints" / f"generator_epoch_{ep:03d}.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found for epoch {ep}: {ckpt_path}")

        state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        generator.load_state_dict(state_dict)

        with torch.no_grad():
            img = generator(z, labels=labels_tensor).squeeze().cpu().numpy()

        ax.imshow(img, cmap="gray", vmin=vmin, vmax=vmax)
        ax.set_title(f"Epoch {ep}", fontsize=10, pad=5)
        ax.axis("off")

    if title:
        fig.suptitle(title, fontsize=12, y=1.02)

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()



def plot_training_losses(
    exp_dir_or_history,
    title="Generator & Discriminator Loss",
    save_path=None,
):
    """
    Plots discriminator and generator losses across training epochs.
    Accepts either an experiment directory containing 'history.json'
    or a history dictionary directly.
    """
    if isinstance(exp_dir_or_history, dict):
        history = exp_dir_or_history
    else:
        history_path = Path(exp_dir_or_history) / "history.json"
        if not history_path.exists():
            raise FileNotFoundError(f"Training history not found: {history_path}")
        with open(history_path, "r", encoding="utf-8") as f:
            history = json.load(f)

    d_loss = history["d_loss"]
    g_loss = history["g_loss"]
    epochs = range(1, len(d_loss) + 1)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, d_loss, label="Discriminator Loss (D)", linewidth=1.8)
    ax.plot(epochs, g_loss, label="Generator Loss (G)", linewidth=1.8)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("BCE Loss")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()