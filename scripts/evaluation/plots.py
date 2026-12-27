# Code for plots

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import torch
import json

from data_pipeline.data_utils import load_digits_dataset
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




# Internal helpers

def _load_history(exp_dir_or_history):
    if isinstance(exp_dir_or_history, dict):
        return exp_dir_or_history
    history_path = Path(exp_dir_or_history) / "history.json"
    if not history_path.exists():
        raise FileNotFoundError(f"Training history not found: {history_path}")
    with open(history_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_generator(exp_dir, checkpoint_tag="final"):
    exp_dir = Path(exp_dir)
    g_cfg = load_config(exp_dir / "generator_config.yaml")
    model_cfg = g_cfg["model"]

    if "num_layers" in model_cfg:
        estimator = build_estimator_from_config(g_cfg.get("backend"))
        generator = create_quantum_generator(**model_cfg, estimator=estimator)
    else:
        generator = create_classical_generator(**model_cfg)

    ckpt_path = exp_dir / "checkpoints" / f"generator_{checkpoint_tag}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    generator.load_state_dict(state_dict)
    generator.eval()
    return generator, g_cfg


def _get_real_images_and_label(g_cfg, dataset=None, label=None):
    if dataset is None:
        dataset = load_digits_dataset(**g_cfg["dataset"])

    images = dataset["images"]
    labels = dataset["labels"]
    model_cfg = g_cfg["model"]

    if model_cfg.get("conditional", False):
        target_label = 0 if label is None else int(label)
        mask = labels == target_label
        return images[mask], target_label

    if label is not None:
        mask = labels == int(label)
        return images[mask], None

    cfg_classes = g_cfg.get("dataset", {}).get("classes")
    if cfg_classes is not None:
        mask = np.isin(labels, cfg_classes)
        return images[mask], None

    return images, None


##############

def plot_discriminator_scores(
    exp_dir_or_history,
    title="Discriminator Scores: D(real) vs D(fake)",
    save_path=None,
):
    """
    Plots average discriminator output probabilities on real and fake images
    across training epochs.
    """
    history = _load_history(exp_dir_or_history)
    d_real = history["d_real_score"]
    d_fake = history["d_fake_score"]
    epochs = range(1, len(d_real) + 1)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, d_real, label="D(real)", linewidth=1.8)
    ax.plot(epochs, d_fake, label="D(fake)", linewidth=1.8)
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1.2, label="Equilibrium (0.5)")

    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Discriminator Probability")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()



def plot_real_vs_generated(
    exp_dir,
    dataset=None,
    num_samples=8,
    checkpoint_tag="final",
    seed=42,
    label=None,
    vmin=-1.0,
    vmax=1.0,
    title="Real vs Generated Samples",
    save_path=None,
):
    """
    Plots a 2-row grid comparing real dataset images (top) against
    generated images from random latent vectors z (bottom).
    """
    generator, g_cfg = _load_generator(exp_dir, checkpoint_tag=checkpoint_tag)
    real_pool, cond_label = _get_real_images_and_label(g_cfg, dataset=dataset, label=label)

    n = min(num_samples, len(real_pool))
    np_rng = np.random.default_rng(seed)
    real_idx = np_rng.choice(len(real_pool), size=n, replace=False)
    real_imgs = real_pool[real_idx]

    torch_rng = torch.Generator().manual_seed(seed)
    z = torch.randn(n, g_cfg["model"]["latent_dim"], generator=torch_rng)
    labels_tensor = (
        torch.full((n,), cond_label, dtype=torch.long) if cond_label is not None else None
    )

    with torch.no_grad():
        fake_imgs = generator(z, labels=labels_tensor).squeeze(1).cpu().numpy()

    fig, axes = plt.subplots(2, n, figsize=(1.6 * n, 3.6))
    if n == 1:
        axes = axes[:, np.newaxis]

    for col in range(n):
        axes[0, col].imshow(real_imgs[col], cmap="gray", vmin=vmin, vmax=vmax)
        axes[1, col].imshow(fake_imgs[col], cmap="gray", vmin=vmin, vmax=vmax)

        for row in range(2):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            for spine in axes[row, col].spines.values():
                spine.set_visible(False)

    axes[0, 0].set_ylabel("Real", fontsize=11, fontweight="bold", labelpad=8)
    axes[1, 0].set_ylabel("Generated", fontsize=11, fontweight="bold", labelpad=8)

    if title:
        fig.suptitle(title, fontsize=12, y=1.02)

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()



def plot_mean_and_error_map(
    exp_dir,
    dataset=None,
    num_generated=128,
    checkpoint_tag="final",
    seed=42,
    label=None,
    vmin=-1.0,
    vmax=1.0,
    title=None,
    save_path=None,
):
    """
    Plots the pixel-wise mean of real images, the mean of generated images,
    and the absolute error map |Mean(Real) - Mean(Generated)|.
    """
    generator, g_cfg = _load_generator(exp_dir, checkpoint_tag=checkpoint_tag)
    real_pool, cond_label = _get_real_images_and_label(g_cfg, dataset=dataset, label=label)

    torch_rng = torch.Generator().manual_seed(seed)
    z = torch.randn(num_generated, g_cfg["model"]["latent_dim"], generator=torch_rng)
    labels_tensor = (
        torch.full((num_generated,), cond_label, dtype=torch.long)
        if cond_label is not None
        else None
    )

    with torch.no_grad():
        fake_imgs = generator(z, labels=labels_tensor).squeeze(1).cpu().numpy()

    mean_real = real_pool.mean(axis=0)
    mean_fake = fake_imgs.mean(axis=0)
    error_map = np.abs(mean_real - mean_fake)
    mae = float(error_map.mean())
    mse = float(((mean_real - mean_fake) ** 2).mean())

    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.2))

    axes[0].imshow(mean_real, cmap="gray", vmin=vmin, vmax=vmax)
    axes[0].set_title(f"Mean Real (N={len(real_pool)})")
    axes[0].axis("off")

    axes[1].imshow(mean_fake, cmap="gray", vmin=vmin, vmax=vmax)
    axes[1].set_title(f"Mean Generated (N={num_generated})")
    axes[1].axis("off")

    im_err = axes[2].imshow(error_map, cmap="magma", vmin=0.0)
    axes[2].set_title(f"|Real - Gen| (MAE={mae:.3f})")
    axes[2].axis("off")
    fig.colorbar(im_err, ax=axes[2], fraction=0.046, pad=0.04)

    fig.suptitle(
        title or f"Prototype Comparison & Error Map (MSE={mse:.4f})",
        fontsize=12,
        y=1.03,
    )

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()



def plot_latent_interpolation(
    exp_dir,
    num_steps=8,
    checkpoint_tag="final",
    seed=42,
    label=None,
    vmin=-1.0,
    vmax=1.0,
    title="Latent Space Interpolation (z1 -> z2)",
    save_path=None,
):
    """
    Linearly interpolates between two random latent vectors z1 and z2
    and plots the generated digit sequence.
    """
    generator, g_cfg = _load_generator(exp_dir, checkpoint_tag=checkpoint_tag)
    latent_dim = g_cfg["model"]["latent_dim"]

    torch_rng = torch.Generator().manual_seed(seed)
    z1 = torch.randn(1, latent_dim, generator=torch_rng)
    z2 = torch.randn(1, latent_dim, generator=torch_rng)

    alphas = torch.linspace(0.0, 1.0, steps=num_steps).unsqueeze(1)
    z_interp = (1.0 - alphas) * z1 + alphas * z2

    if g_cfg["model"].get("conditional", False):
        cls_idx = 0 if label is None else int(label)
        labels_tensor = torch.full((num_steps,), cls_idx, dtype=torch.long)
    else:
        labels_tensor = None

    with torch.no_grad():
        interp_imgs = generator(z_interp, labels=labels_tensor).squeeze(1).cpu().numpy()

    fig, axes = plt.subplots(1, num_steps, figsize=(1.8 * num_steps, 2.3))
    if num_steps == 1:
        axes = [axes]

    for ax, img, alpha in zip(axes, interp_imgs, alphas.squeeze(1).tolist()):
        ax.imshow(img, cmap="gray", vmin=vmin, vmax=vmax)
        ax.set_title(f"t={alpha:.2f}", fontsize=9, pad=4)
        ax.axis("off")

    if title:
        fig.suptitle(title, fontsize=12, y=1.03)

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()