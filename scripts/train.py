# Function for training (for any type) reading .yaml

import argparse
import json
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from data_pipeline.data_utils import load_digits_dataset
from scripts.models.classical_generator import (
    count_parameters,
    create_classical_generator,
    create_experiment_folder,
    load_config,
    save_config,
)
from scripts.models.discriminator import create_discriminator
from scripts.models.quantum_generator import (
    build_estimator_from_config,
    create_quantum_generator,
)


def _set_seed(seed):
    """Sets random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _prepare_dataloader(dataset_cfg, batch_size):
    """Loads digits dataset and wraps it into a PyTorch DataLoader."""
    dataset = load_digits_dataset(**dataset_cfg)
    images = torch.tensor(dataset["images"], dtype=torch.float32).unsqueeze(1)  # (N, 1, 8, 8)
    labels = torch.tensor(dataset["labels"], dtype=torch.long)

    tensor_ds = TensorDataset(images, labels)
    loader = DataLoader(tensor_ds, batch_size=batch_size, shuffle=True)
    unique_classes = sorted(torch.unique(labels).tolist())
    return loader, unique_classes


def _build_fixed_inputs(num_samples, latent_dim, conditional, unique_classes, device):
    """Creates fixed latent noise (and labels if conditional) to track visual progress."""
    fixed_z = torch.randn(num_samples, latent_dim, device=device)
    if conditional:
        fixed_labels = torch.tensor(
            [unique_classes[i % len(unique_classes)] for i in range(num_samples)],
            dtype=torch.long,
            device=device,
        )
    else:
        fixed_labels = None
    return fixed_z, fixed_labels


def _save_sample_grid(generator, fixed_z, fixed_labels, save_path, epoch):
    """Generates a 4x4 grid of images from fixed noise and saves it to disk."""
    generator.eval()
    with torch.no_grad():
        fake_imgs = generator(fixed_z, labels=fixed_labels).cpu().squeeze(1).numpy()
    generator.train()

    n_imgs = len(fake_imgs)
    cols = 4
    rows = int(np.ceil(n_imgs / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.6, rows * 1.6))
    axes = np.atleast_1d(axes).ravel()

    for idx, ax in enumerate(axes):
        if idx < n_imgs:
            ax.imshow(fake_imgs[idx], cmap="gray", vmin=-1.0, vmax=1.0)
            if fixed_labels is not None:
                ax.set_title(f"c={int(fixed_labels[idx])}", fontsize=8, pad=2)
        ax.axis("off")

    fig.suptitle(f"Generated Samples - Epoch {epoch}", fontsize=11)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _save_checkpoint(generator, discriminator, exp_dir, tag):
    """Saves generator and discriminator weights inside exp_dir/checkpoints/."""
    ckpt_dir = Path(exp_dir) / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(generator.state_dict(), ckpt_dir / f"generator_{tag}.pt")
    torch.save(discriminator.state_dict(), ckpt_dir / f"discriminator_{tag}.pt")


def _save_history(history, exp_dir):
    """Saves training metrics dictionary to JSON."""
    with open(Path(exp_dir) / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


def _spsa_generator_step(
    q_gen,
    discriminator,
    criterion,
    z,
    g_labels,
    d_labels,
    real_targets,
    device,
    step_idx,
    lr,
    c_init=0.1,
    A=10.0,
    alpha=0.602,
    gamma=0.101,
):
    """
    Performs one SPSA (Simultaneous Perturbation Stochastic Approximation)
    optimization step on the quantum generator without backpropagation.
    """
    params = [p for p in q_gen.parameters() if p.requires_grad]
    a_k = lr / ((step_idx + 1.0 + A) ** alpha)
    c_k = c_init / ((step_idx + 1.0) ** gamma)

    # Rademacher perturbations (+1 / -1) with the same shape as each parameter tensor
    deltas = [
        (torch.randint(0, 2, p.shape, device=p.device, dtype=p.dtype) * 2.0 - 1.0)
        for p in params
    ]

    with torch.no_grad():
        # Evaluate at theta + c_k * delta
        for p, d in zip(params, deltas):
            p.add_(c_k * d)
        fake_plus = q_gen(z, labels=g_labels).to(device)
        loss_plus = criterion(discriminator(fake_plus, labels=d_labels), real_targets).item()

        # Evaluate at theta - c_k * delta (subtract 2 * c_k * delta from theta + c_k * delta)
        for p, d in zip(params, deltas):
            p.sub_(2.0 * c_k * d)
        fake_minus = q_gen(z, labels=g_labels).to(device)
        loss_minus = criterion(discriminator(fake_minus, labels=d_labels), real_targets).item()

        # Restore theta and apply SPSA gradient estimate
        grad_scale = (loss_plus - loss_minus) / (2.0 * c_k)
        for p, d in zip(params, deltas):
            p.add_(c_k * d)              # restore original theta
            p.sub_(a_k * grad_scale * d) # theta <- theta - a_k * g_hat

    return 0.5 * (loss_plus + loss_minus)


# ==============================================================================
# 1. CLASSICAL PATCH-GAN TRAINING
# ==============================================================================
def train_classical_gan(
    config_path="config/classical_gen.yaml",
    disc_config_path=None,
    experiments_dir="experiments/generators/classical",
):
    """
    Trains the Classical Patch-GAN baseline and saves checkpoints, sample grids,
    configurations, and training metrics.
    """
    g_cfg = load_config(config_path)
    train_cfg = g_cfg["training"]
    d_cfg = load_config(disc_config_path or train_cfg["discriminator_config"])

    _set_seed(train_cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Experiment folder & configuration snapshot
    exp_dir = create_experiment_folder(experiments_dir, g_cfg.get("experiment_name", "classical_gan"))
    samples_dir = exp_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    save_config(g_cfg, exp_dir, filename="generator_config.yaml")
    save_config(d_cfg, exp_dir, filename="discriminator_config.yaml")

    # 2. Dataset & DataLoader
    dataloader, unique_classes = _prepare_dataloader(
        g_cfg["dataset"], batch_size=train_cfg["batch_size"]
    )

    # 3. Models
    c_gen = create_classical_generator(**g_cfg["model"]).to(device)
    disc = create_discriminator(**d_cfg["model"]).to(device)

    print(f"[Classical GAN] Experiment dir: {exp_dir} | Device: {device}")
    print(f"Generator params: {count_parameters(c_gen)} | Discriminator params: {count_parameters(disc)}")

    # 4. Loss & Optimizers
    criterion = nn.BCELoss()
    g_opt_cfg = g_cfg["optimizer"]
    d_opt_cfg = d_cfg["optimizer"]

    opt_g = torch.optim.Adam(
        c_gen.parameters(),
        lr=g_opt_cfg["lr"],
        betas=tuple(g_opt_cfg.get("betas", (0.5, 0.999))),
    )
    opt_d = torch.optim.Adam(
        disc.parameters(),
        lr=d_opt_cfg["lr"],
        betas=tuple(d_opt_cfg.get("betas", (0.5, 0.999))),
    )

    # Fixed noise for tracking visual progression across epochs
    latent_dim = g_cfg["model"]["latent_dim"]
    g_cond = g_cfg["model"].get("conditional", False)
    d_cond = d_cfg["model"].get("conditional", False)
    fixed_z, fixed_labels = _build_fixed_inputs(
        16, latent_dim, g_cond, unique_classes, device=device
    )

    history = {"d_loss": [], "g_loss": [], "d_real_score": [], "d_fake_score": []}
    epochs = train_cfg["epochs"]
    save_every = train_cfg.get("save_every", 20)

    # 5. Adversarial Training Loop
    for epoch in range(1, epochs + 1):
        c_gen.train()
        disc.train()

        epoch_d_loss, epoch_g_loss = 0.0, 0.0
        epoch_real_score, epoch_fake_score = 0.0, 0.0
        num_batches = len(dataloader)

        for real_imgs, batch_labels in dataloader:
            bs = real_imgs.size(0)
            real_imgs = real_imgs.to(device)
            g_labels = batch_labels.to(device) if g_cond else None
            d_labels = batch_labels.to(device) if d_cond else None

            real_targets = torch.ones(bs, 1, device=device)
            fake_targets = torch.zeros(bs, 1, device=device)

            # --- Step A: Update Discriminator ---
            opt_d.zero_grad()
            real_preds = disc(real_imgs, labels=d_labels)
            loss_real = criterion(real_preds, real_targets)

            z = torch.randn(bs, latent_dim, device=device)
            fake_imgs = c_gen(z, labels=g_labels).detach()
            fake_preds = disc(fake_imgs, labels=d_labels)
            loss_fake = criterion(fake_preds, fake_targets)

            d_loss = 0.5 * (loss_real + loss_fake)
            d_loss.backward()
            opt_d.step()

            # --- Step B: Update Classical Generator ---
            opt_g.zero_grad()
            z = torch.randn(bs, latent_dim, device=device)
            gen_imgs = c_gen(z, labels=g_labels)
            gen_preds = disc(gen_imgs, labels=d_labels)

            g_loss = criterion(gen_preds, real_targets)
            g_loss.backward()
            opt_g.step()

            epoch_d_loss += d_loss.item()
            epoch_g_loss += g_loss.item()
            epoch_real_score += real_preds.mean().item()
            epoch_fake_score += fake_preds.mean().item()

        history["d_loss"].append(epoch_d_loss / num_batches)
        history["g_loss"].append(epoch_g_loss / num_batches)
        history["d_real_score"].append(epoch_real_score / num_batches)
        history["d_fake_score"].append(epoch_fake_score / num_batches)

        if epoch == 1 or epoch % save_every == 0 or epoch == epochs:
            print(
                f"Epoch [{epoch:03d}/{epochs:03d}] | "
                f"D_loss: {history['d_loss'][-1]:.4f} | G_loss: {history['g_loss'][-1]:.4f} | "
                f"D(real): {history['d_real_score'][-1]:.3f} | D(fake): {history['d_fake_score'][-1]:.3f}"
            )
            _save_sample_grid(
                c_gen, fixed_z, fixed_labels, samples_dir / f"epoch_{epoch:03d}.png", epoch
            )
            _save_checkpoint(c_gen, disc, exp_dir, tag=f"epoch_{epoch:03d}")

    _save_checkpoint(c_gen, disc, exp_dir, tag="final")
    _save_history(history, exp_dir)

    return {
        "exp_dir": exp_dir,
        "generator": c_gen,
        "discriminator": disc,
        "history": history,
    }


# ==============================================================================
# 2. QUANTUM PATCH-GAN TRAINING
# ==============================================================================
def train_quantum_gan(
    config_path="config/quantum_gen.yaml",
    disc_config_path=None,
    experiments_dir="experiments/generators/quantum",
):
    """
    Trains the Hybrid Quantum Patch-GAN (with Parameter-Shift/Adam, PyTorch GPU
    statevector, or SPSA) and saves checkpoints, sample grids, configurations,
    and training metrics.
    """
    q_cfg = load_config(config_path)
    train_cfg = q_cfg["training"]
    d_cfg = load_config(disc_config_path or train_cfg["discriminator_config"])

    _set_seed(train_cfg.get("seed", 42))
    # Classical discriminator can use GPU; Qiskit TorchConnector runs on CPU,
    # while TorchQuantumPatchGenerator supports GPU directly.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Experiment folder & configuration snapshot
    exp_dir = create_experiment_folder(experiments_dir, q_cfg.get("experiment_name", "quantum_gan"))
    samples_dir = exp_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    save_config(q_cfg, exp_dir, filename="generator_config.yaml")
    save_config(d_cfg, exp_dir, filename="discriminator_config.yaml")

    # 2. Dataset & DataLoader
    dataloader, unique_classes = _prepare_dataloader(
        q_cfg["dataset"], batch_size=train_cfg["batch_size"]
    )

    # 3. Models (Estimator built from YAML backend section)
    estimator = build_estimator_from_config(q_cfg.get("backend"))
    q_gen = create_quantum_generator(**q_cfg["model"], estimator=estimator)
    qg_device = device if getattr(q_gen, "supports_gpu", False) else torch.device("cpu")
    q_gen = q_gen.to(qg_device)
    disc = create_discriminator(**d_cfg["model"]).to(device)

    print(f"[Quantum GAN] Experiment dir: {exp_dir} | D device: {device} | QG device: {qg_device}")
    print(f"Generator params: {count_parameters(q_gen)} | Discriminator params: {count_parameters(disc)}")

    # 4. Loss & Optimizers
    criterion = nn.BCELoss()
    g_opt_cfg = q_cfg["optimizer"]
    g_opt_type = g_opt_cfg.get("type", "adam").lower()
    d_opt_cfg = d_cfg["optimizer"]

    if g_opt_type == "adam":
        opt_g = torch.optim.Adam(
            q_gen.parameters(),
            lr=g_opt_cfg["lr"],
            betas=tuple(g_opt_cfg.get("betas", (0.5, 0.999))),
        )
    elif g_opt_type == "spsa":
        opt_g = None  # Handled explicitly via _spsa_generator_step
    else:
        raise ValueError(f"Unsupported quantum optimizer '{g_opt_type}'. Use 'adam' or 'spsa'.")

    opt_d = torch.optim.Adam(
        disc.parameters(),
        lr=d_opt_cfg["lr"],
        betas=tuple(d_opt_cfg.get("betas", (0.5, 0.999))),
    )

    # Fixed noise for tracking visual progression across epochs
    latent_dim = q_cfg["model"]["latent_dim"]
    g_cond = q_cfg["model"].get("conditional", False)
    d_cond = d_cfg["model"].get("conditional", False)
    fixed_z, fixed_labels = _build_fixed_inputs(
        16, latent_dim, g_cond, unique_classes, device=qg_device
    )

    history = {"d_loss": [], "g_loss": [], "d_real_score": [], "d_fake_score": []}
    epochs = train_cfg["epochs"]
    save_every = train_cfg.get("save_every", 10)
    g_steps = int(train_cfg.get("g_steps", 1))
    real_label_val = float(train_cfg.get("real_label_smooth", 1.0))
    diversity_weight = float(train_cfg.get("diversity_weight", 0.0))
    diversity_target = float(train_cfg.get("diversity_target", 0.15))

    spsa_step = 0
    train_start_time = time.perf_counter()

    # 5. Adversarial Training Loop
    for epoch in range(1, epochs + 1):
        epoch_start_time = time.perf_counter()
        q_gen.train()
        disc.train()

        epoch_d_loss, epoch_g_loss = 0.0, 0.0
        epoch_real_score, epoch_fake_score = 0.0, 0.0
        num_batches = len(dataloader)

        for batch_idx, (real_imgs, batch_labels) in enumerate(dataloader, start=1):
            batch_start_time = time.perf_counter()
            bs = real_imgs.size(0)
            real_imgs = real_imgs.to(device)
            g_labels = batch_labels.to(qg_device) if g_cond else None
            d_labels = batch_labels.to(device) if d_cond else None

            real_targets = torch.ones(bs, 1, device=device)
            real_smooth_targets = torch.full((bs, 1), real_label_val, device=device)
            fake_targets = torch.zeros(bs, 1, device=device)

            # --- Step A: Update Discriminator ---
            opt_d.zero_grad()
            real_preds = disc(real_imgs, labels=d_labels)
            loss_real = criterion(real_preds, real_smooth_targets)

            z = torch.randn(bs, latent_dim, device=qg_device)
            with torch.no_grad():
                fake_imgs = q_gen(z, labels=g_labels).to(device)
            fake_preds = disc(fake_imgs, labels=d_labels)
            loss_fake = criterion(fake_preds, fake_targets)

            d_loss = 0.5 * (loss_real + loss_fake)
            d_loss.backward()
            opt_d.step()

            # --- Step B: Update Quantum Generator ---
            g_loss_batch = 0.0
            for _ in range(g_steps):
                z = torch.randn(bs, latent_dim, device=qg_device)
                if g_opt_type == "adam":
                    opt_g.zero_grad()
                    gen_imgs = q_gen(z, labels=g_labels).to(device)
                    gen_preds = disc(gen_imgs, labels=d_labels)
                    g_loss_val = criterion(gen_preds, real_targets)

                    # Mode-seeking hinge regularization to prevent mode collapse
                    if diversity_weight > 0.0 and bs >= 2:
                        if g_cond:
                            z2 = torch.randn(bs, latent_dim, device=qg_device)
                            gen_imgs_2 = q_gen(z2, labels=g_labels).to(device)
                            img_diff = torch.mean(
                                torch.abs(gen_imgs - gen_imgs_2), dim=(1, 2, 3)
                            )
                            z_diff = torch.mean(torch.abs(z - z2), dim=1)
                        else:
                            half = bs // 2
                            img_diff = torch.mean(
                                torch.abs(gen_imgs[:half] - gen_imgs[half : 2 * half]),
                                dim=(1, 2, 3),
                            )
                            z_diff = torch.mean(
                                torch.abs(z[:half] - z[half : 2 * half]), dim=1
                            )
                        div_loss = torch.clamp(
                            diversity_target - img_diff / (z_diff + 1e-6), min=0.0
                        ).mean()
                        g_loss_val = g_loss_val + diversity_weight * div_loss

                    g_loss_val.backward()
                    opt_g.step()
                    g_loss_batch += g_loss_val.item()
                else:
                    g_loss_batch += _spsa_generator_step(
                        q_gen=q_gen,
                        discriminator=disc,
                        criterion=criterion,
                        z=z,
                        g_labels=g_labels,
                        d_labels=d_labels,
                        real_targets=real_targets,
                        device=device,
                        step_idx=spsa_step,
                        lr=g_opt_cfg["lr"],
                        c_init=g_opt_cfg.get("spsa_c", 0.1),
                        A=g_opt_cfg.get("spsa_A", 10.0),
                    )
                    spsa_step += 1

            epoch_d_loss += d_loss.item()
            epoch_g_loss += g_loss_batch / g_steps
            epoch_real_score += real_preds.mean().item()
            epoch_fake_score += fake_preds.mean().item()

            batch_elapsed = time.perf_counter() - batch_start_time
            if epoch == 1 and (batch_idx == 1 or batch_idx % 3 == 0 or batch_idx == num_batches):
                est_epoch = (time.perf_counter() - epoch_start_time) / batch_idx * num_batches
                print(
                    f"  [Epoch 1 | Batch {batch_idx:02d}/{num_batches:02d}] "
                    f"batch: {batch_elapsed:.2f}s | est. epoch: {est_epoch:.1f}s "
                    f"(~{est_epoch * epochs / 60:.1f} min total)"
                )

        history["d_loss"].append(epoch_d_loss / num_batches)
        history["g_loss"].append(epoch_g_loss / num_batches)
        history["d_real_score"].append(epoch_real_score / num_batches)
        history["d_fake_score"].append(epoch_fake_score / num_batches)

        epoch_elapsed = time.perf_counter() - epoch_start_time
        total_elapsed = time.perf_counter() - train_start_time

        if epoch == 1 or epoch % save_every == 0 or epoch == epochs:
            avg_epoch_time = total_elapsed / epoch
            eta_seconds = avg_epoch_time * (epochs - epoch)
            print(
                f"Epoch [{epoch:03d}/{epochs:03d}] | "
                f"D_loss: {history['d_loss'][-1]:.4f} | G_loss: {history['g_loss'][-1]:.4f} | "
                f"D(real): {history['d_real_score'][-1]:.3f} | D(fake): {history['d_fake_score'][-1]:.3f} | "
                f"Time: {epoch_elapsed:.1f}s | Elapsed: {total_elapsed / 60:.1f}m | ETA: {eta_seconds / 60:.1f}m"
            )
            _save_sample_grid(
                q_gen, fixed_z, fixed_labels, samples_dir / f"epoch_{epoch:03d}.png", epoch
            )
            _save_checkpoint(q_gen, disc, exp_dir, tag=f"epoch_{epoch:03d}")

    _save_checkpoint(q_gen, disc, exp_dir, tag="final")
    _save_history(history, exp_dir)

    total_time = time.perf_counter() - train_start_time
    print(f"[Quantum GAN] Training finished in {total_time:.1f}s ({total_time / 60:.2f} min).")

    return {
        "exp_dir": exp_dir,
        "generator": q_gen,
        "discriminator": disc,
        "history": history,
    }


# ==============================================================================
# CLI ENTRY POINT (optional, besides importing in main.ipynb)
# ==============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Classical or Quantum Patch-GAN")
    parser.add_argument("--mode", choices=["classical", "quantum"], required=True)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--disc_config", type=str, default=None)
    args = parser.parse_args()

    if args.mode == "classical":
        train_classical_gan(
            config_path=args.config or "config/classical_gen.yaml",
            disc_config_path=args.disc_config,
        )
    else:
        train_quantum_gan(
            config_path=args.config or "config/quantum_gen.yaml",
            disc_config_path=args.disc_config,
        )