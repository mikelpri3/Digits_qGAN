from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from data_pipeline.data_utils import load_digits_dataset
from scripts.models.classical_generator import (
    count_parameters,
    create_classical_generator,
    load_config,
)
from scripts.models.quantum_generator import (
    build_estimator_from_config,
    create_quantum_generator,
)
from scripts.train import CASClassifier, train_cas_classifier


_FEATURE_EXTRACTOR_CACHE = {}


class _DigitFeatureExtractor(nn.Module):
    """Lightweight CNN trained on real 8x8 digits to extract 32D features for FD."""

    def __init__(self, feature_dim=32, num_classes=10):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
        )
        self.embed = nn.Linear(32 * 2 * 2, feature_dim)
        self.classifier = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Linear(feature_dim, num_classes),
        )

    def forward_features(self, x):
        return self.embed(self.conv(x))

    def forward(self, x):
        feats = self.forward_features(x)
        return self.classifier(feats)


def get_digit_feature_extractor(device=None, seed=42, epochs=30):
    """
    Returns a frozen CNN feature extractor trained on all 10 classes of load_digits
    (normalized to [-1, 1]) and caches it for consistent FD evaluation.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    cache_key = (str(device), seed)
    if cache_key in _FEATURE_EXTRACTOR_CACHE:
        return _FEATURE_EXTRACTOR_CACHE[cache_key]

    rng_state = torch.random.get_rng_state()
    torch.manual_seed(seed)

    digits = load_digits()
    images = (digits.images.astype(np.float32) / 8.0) - 1.0  # [-1, 1]
    labels = digits.target.astype(np.int64)

    x_train, x_val, y_train, y_val = train_test_split(
        images, labels, test_size=0.2, random_state=seed, stratify=labels
    )

    train_ds = TensorDataset(
        torch.tensor(x_train).unsqueeze(1), torch.tensor(y_train)
    )
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)

    model = _DigitFeatureExtractor().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for _ in range(epochs):
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        val_x = torch.tensor(x_val, device=device).unsqueeze(1)
        val_y = torch.tensor(y_val, device=device)
        val_acc = (model(val_x).argmax(dim=1) == val_y).float().mean().item()

    for p in model.parameters():
        p.requires_grad_(False)

    torch.random.set_rng_state(rng_state)
    print(f"[Metrics] Auxiliary 8x8 digit feature extractor ready (val acc: {val_acc:.3f}).")
    _FEATURE_EXTRACTOR_CACHE[cache_key] = model
    return model


def compute_frechet_distance(real_features, fake_features, eps=1e-6):
    """
    Computes Frechet Distance between real and generated feature distributions:
    FD = ||mu_r - mu_g||^2 + Tr(Sigma_r + Sigma_g - 2 * (Sigma_r @ Sigma_g)^(1/2)).
    """
    mu_r = np.mean(real_features, axis=0)
    mu_g = np.mean(fake_features, axis=0)

    dim = real_features.shape[1]
    reg = eps * np.eye(dim, dtype=np.float64)
    sigma_r = np.cov(real_features, rowvar=False).astype(np.float64) + reg
    sigma_g = np.cov(fake_features, rowvar=False).astype(np.float64) + reg

    eigvals_r, eigvecs_r = np.linalg.eigh(sigma_r)
    sqrt_r = eigvecs_r @ np.diag(np.sqrt(np.maximum(eigvals_r, 0.0))) @ eigvecs_r.T

    middle = sqrt_r @ sigma_g @ sqrt_r
    prod_eigvals = np.linalg.eigvalsh(middle)
    tr_covmean = float(np.sum(np.sqrt(np.maximum(prod_eigvals, 0.0))))

    diff = mu_r - mu_g
    fd = float(np.dot(diff, diff) + np.trace(sigma_r) + np.trace(sigma_g) - 2.0 * tr_covmean)
    return max(fd, 0.0)


def compute_ssim_scores(real_imgs, fake_imgs, win_size=3, data_range=2.0):
    """
    Computes windowed SSIM on 8x8 images in [-1, 1]:
    - ssim_1nn: average max SSIM of each generated image against real samples.
    - ssim_prototype: SSIM between the mean generated image and mean real prototype.
    """
    real_t = torch.as_tensor(real_imgs, dtype=torch.float32)
    fake_t = torch.as_tensor(fake_imgs, dtype=torch.float32)
    if real_t.ndim == 3:
        real_t = real_t.unsqueeze(1)
    if fake_t.ndim == 3:
        fake_t = fake_t.unsqueeze(1)

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    k_elems = float(win_size * win_size)

    def _window_stats(imgs):
        patches = F.unfold(imgs, kernel_size=win_size, stride=1)  # (N, K, W)
        patches = patches.transpose(1, 2)                          # (N, W, K)
        mu = patches.mean(dim=-1)                                  # (N, W)
        centered = patches - mu.unsqueeze(-1)
        var = (centered ** 2).mean(dim=-1)                         # (N, W)
        return mu, centered, var

    mu_r, cen_r, var_r = _window_stats(real_t)
    mu_f, cen_f, var_f = _window_stats(fake_t)

    cov = torch.einsum("fwk,rwk->frw", cen_f, cen_r) / k_elems
    num = (2.0 * mu_f[:, None, :] * mu_r[None, :, :] + c1) * (2.0 * cov + c2)
    den = (
        (mu_f[:, None, :] ** 2 + mu_r[None, :, :] ** 2 + c1)
        * (var_f[:, None, :] + var_r[None, :, :] + c2)
    )
    ssim_matrix = (num / den).mean(dim=-1)  # (N_fake, N_real)
    ssim_1nn = float(ssim_matrix.max(dim=1).values.mean().item())

    # Prototype SSIM: mean(real) vs mean(fake)
    proto_r = real_t.mean(dim=0, keepdim=True)
    proto_f = fake_t.mean(dim=0, keepdim=True)
    p_mu_r, p_cen_r, p_var_r = _window_stats(proto_r)
    p_mu_f, p_cen_f, p_var_f = _window_stats(proto_f)
    p_cov = (p_cen_f * p_cen_r).mean(dim=-1)
    p_num = (2.0 * p_mu_f * p_mu_r + c1) * (2.0 * p_cov + c2)
    p_den = (p_mu_f ** 2 + p_mu_r ** 2 + c1) * (p_var_f + p_var_r + c2)
    ssim_prototype = float((p_num / p_den).mean().item())

    return {"ssim_1nn": ssim_1nn, "ssim_prototype": ssim_prototype}


def _resolve_experiment_dir(exp_name_or_path):
    """Resolves either a full path or a folder name inside experiments/generators/."""
    candidate = Path(exp_name_or_path)
    if candidate.exists():
        return candidate

    search_roots = (
        Path("experiments/generators/classical"),
        Path("experiments/generators/quantum"),
    )
    for root in search_roots:
        target = root / exp_name_or_path
        if target.exists():
            return target

    raise FileNotFoundError(
        f"Experiment folder '{exp_name_or_path}' not found directly or under "
        "experiments/generators/{classical,quantum}/."
    )


def _load_generator_for_eval(exp_dir, checkpoint_tag="final", fast_eval=True):
    """Loads generator weights and config from an experiment folder."""
    g_cfg = load_config(exp_dir / "generator_config.yaml")
    model_cfg = g_cfg["model"]
    is_quantum = "num_layers" in model_cfg

    if is_quantum:
        backend_cfg = dict(g_cfg.get("backend") or {})
        if fast_eval and backend_cfg.get("type", "statevector") == "statevector":
            backend_cfg["type"] = "torch_statevector"
        estimator = build_estimator_from_config(backend_cfg)
        generator = create_quantum_generator(**model_cfg, estimator=estimator)
    else:
        generator = create_classical_generator(**model_cfg)

    ckpt_path = exp_dir / "checkpoints" / f"generator_{checkpoint_tag}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    generator.load_state_dict(state_dict)
    generator.eval()
    return generator, g_cfg, is_quantum


def evaluate_experiment(
    exp_name_or_path,
    num_generated=256,
    checkpoint_tag="final",
    seed=42,
    fast_eval=True,
    feature_extractor=None,
):
    """
    Evaluates a trained Classical or Quantum Patch-GAN experiment folder using
    Frechet Distance (FD) and SSIM (1-NN and prototype).
    """
    exp_dir = _resolve_experiment_dir(exp_name_or_path)
    generator, g_cfg, is_quantum = _load_generator_for_eval(
        exp_dir, checkpoint_tag=checkpoint_tag, fast_eval=fast_eval
    )
    num_params = count_parameters(generator)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if feature_extractor is None:
        feature_extractor = get_digit_feature_extractor(device=device, seed=42)

    gen_device = (
        device
        if (not is_quantum or getattr(generator, "supports_gpu", False))
        else torch.device("cpu")
    )
    generator = generator.to(gen_device)

    dataset = load_digits_dataset(**g_cfg["dataset"])
    real_imgs = dataset["images"]
    real_labels = dataset["labels"]
    classes = sorted(np.unique(real_labels).tolist())

    is_cond = g_cfg["model"].get("conditional", False)
    latent_dim = g_cfg["model"]["latent_dim"]
    torch_rng = torch.Generator(device=gen_device).manual_seed(seed)
    z = torch.randn(num_generated, latent_dim, generator=torch_rng, device=gen_device)

    if is_cond:
        fake_labels_np = np.array(
            [classes[i % len(classes)] for i in range(num_generated)], dtype=np.int64
        )
        fake_labels_t = torch.tensor(fake_labels_np, dtype=torch.long, device=gen_device)
    else:
        fake_labels_np = None
        fake_labels_t = None

    with torch.no_grad():
        fake_imgs_t = generator(z, labels=fake_labels_t)
        fake_imgs_np = fake_imgs_t.squeeze(1).cpu().numpy()

        real_t = torch.tensor(real_imgs, dtype=torch.float32, device=device).unsqueeze(1)
        real_feats = feature_extractor.forward_features(real_t).cpu().numpy()
        fake_feats = feature_extractor.forward_features(fake_imgs_t.to(device)).cpu().numpy()

    fd = compute_frechet_distance(real_feats, fake_feats)

    if is_cond:
        ssim_1nn_list, ssim_proto_list = [], []
        for cls in classes:
            r_cls = real_imgs[real_labels == cls]
            f_cls = fake_imgs_np[fake_labels_np == cls]
            scores = compute_ssim_scores(r_cls, f_cls)
            ssim_1nn_list.append(scores["ssim_1nn"])
            ssim_proto_list.append(scores["ssim_prototype"])
        ssim_1nn = float(np.mean(ssim_1nn_list))
        ssim_prototype = float(np.mean(ssim_proto_list))
    else:
        scores = compute_ssim_scores(real_imgs, fake_imgs_np)
        ssim_1nn = scores["ssim_1nn"]
        ssim_prototype = scores["ssim_prototype"]

    return {
        "experiment": exp_dir.name,
        "exp_dir": str(exp_dir),
        "model_type": "quantum" if is_quantum else "classical",
        "num_params": num_params,
        "frechet_distance": fd,
        "ssim_1nn": ssim_1nn,
        "ssim_prototype": ssim_prototype,
    }


def benchmark_experiments(
    classical_exps,
    quantum_exps,
    num_generated=256,
    checkpoint_tag="final",
    seed=42,
):
    """
    Evaluates lists of classical and quantum experiment folder names/paths,
    prints a summary table, and returns sorted results for plotting.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feat_extractor = get_digit_feature_extractor(device=device, seed=42)

    classical_results = [
        evaluate_experiment(
            exp,
            num_generated=num_generated,
            checkpoint_tag=checkpoint_tag,
            seed=seed,
            feature_extractor=feat_extractor,
        )
        for exp in classical_exps
    ]
    quantum_results = [
        evaluate_experiment(
            exp,
            num_generated=num_generated,
            checkpoint_tag=checkpoint_tag,
            seed=seed,
            feature_extractor=feat_extractor,
        )
        for exp in quantum_exps
    ]

    classical_results.sort(key=lambda r: r["num_params"])
    quantum_results.sort(key=lambda r: r["num_params"])

    print(
        f"\n{'Type':<10} | {'Params':>6} | {'FD':>10} | {'SSIM 1-NN ':>14} | {'SSIM Proto':>15} | Experiment"
    )
    print("-" * 92)
    for row in classical_results + quantum_results:
        print(
            f"{row['model_type'].capitalize():<10} | "
            f"{row['num_params']:>6} | "
            f"{row['frechet_distance']:>10.4f} | "
            f"{row['ssim_1nn']:>14.4f} | "
            f"{row['ssim_prototype']:>15.4f} | "
            f"{row['experiment']}"
        )

    return {"classical": classical_results, "quantum": quantum_results}


def plot_parameter_benchmark(
    results,
    ssim_metric="ssim_1nn",
    title="Classical vs Quantum Patch-GAN: Performance vs Parameter Count",
    save_path=None,
):
    """
    Plots Frechet Distance (lower is better) and SSIM (higher is better)
    as a function of trainable parameter count for classical and quantum models.
    """
    c_res = results["classical"]
    q_res = results["quantum"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for ax, metric_key, ylabel, sub_title in [
        (axes[0], "frechet_distance", "Frechet Distance", "Feature Distribution Quality (FD)"),
        (
            axes[1],
            ssim_metric,
            "SSIM",
            "Structural Similarity (1-NN SSIM)" if ssim_metric == "ssim_1nn" else "Structural Similarity (Prototype SSIM)",
        ),
    ]:
        if c_res:
            cx = [r["num_params"] for r in c_res]
            cy = [r[metric_key] for r in c_res]
            ax.plot(cx, cy, marker="o", linewidth=2.0, markersize=7, label="Classical Patch-GAN")
            for x_val, y_val in zip(cx, cy):
                ax.annotate(f"{x_val}", (x_val, y_val), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)

        if q_res:
            qx = [r["num_params"] for r in q_res]
            qy = [r[metric_key] for r in q_res]
            ax.plot(qx, qy, marker="s", linewidth=2.0, markersize=7, label="Quantum Patch-GAN")
            for x_val, y_val in zip(qx, qy):
                ax.annotate(f"{x_val}", (x_val, y_val), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8)

        ax.set_xlabel("Trainable Generator Parameters")
        ax.set_ylabel(ylabel)
        ax.set_title(sub_title)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()

    if title:
        fig.suptitle(title, fontsize=13, y=1.03)

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_ablation_comparison(
    exp_names,
    labels=None,
    num_generated=256,
    checkpoint_tag="final",
    seed=42,
    ssim_metric="ssim_1nn",
    title="Quantum Circuit Ablation Comparison",
    save_path=None,
):
    """
    Evaluates a list of experiment folders (e.g., none vs 2d_grid vs full)
    and plots bar charts for Frechet Distance and SSIM.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feat_extractor = get_digit_feature_extractor(device=device, seed=42)

    rows = [
        evaluate_experiment(
            exp,
            num_generated=num_generated,
            checkpoint_tag=checkpoint_tag,
            seed=seed,
            feature_extractor=feat_extractor,
        )
        for exp in exp_names
    ]
    display_labels = labels or [r["experiment"] for r in rows]
    fd_vals = [r["frechet_distance"] for r in rows]
    ssim_vals = [r[ssim_metric] for r in rows]

    x = np.arange(len(display_labels))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    bars0 = axes[0].bar(x, fd_vals, width=0.55)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(display_labels, rotation=15, ha="right")
    axes[0].set_ylabel("Frechet Distance (lower is better)")
    axes[0].set_title("Frechet Distance")
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars0, fd_vals):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val, f"{val:.3f}", ha="center", va="bottom", fontsize=9)

    bars1 = axes[1].bar(x, ssim_vals, width=0.55)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(display_labels, rotation=15, ha="right")
    axes[1].set_ylabel("SSIM (higher is better)")
    axes[1].set_title("Structural Similarity (SSIM)")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars1, ssim_vals):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val, f"{val:.3f}", ha="center", va="bottom", fontsize=9)

    if title:
        fig.suptitle(title, fontsize=13, y=1.03)

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    return rows

def evaluate_cas(
    cas_result_or_exp,
    classifiers_dir="experiments/classifiers",
    eval_on="test",
    test_size=0.3,
    seed=42,
    num_samples_per_class=200,
    epochs=30,
    checkpoint_tag="final",
):
    """
    Evaluates a CAS classifier (either the dict returned by train_cas_classifier
    or an experiment/classifier folder name/path) on real handwritten digits.
    """
    if isinstance(cas_result_or_exp, (str, Path)):
        cas_info = train_cas_classifier(
            cas_result_or_exp,
            classifiers_dir=classifiers_dir,
            num_samples_per_class=num_samples_per_class,
            epochs=epochs,
            checkpoint_tag=checkpoint_tag,
            seed=seed,
        )
    else:
        cas_info = cas_result_or_exp

    classifier = cas_info["classifier"]
    classes = cas_info["classes"]
    device = next(classifier.parameters()).device

    dataset = load_digits_dataset(classes=classes, normalize=True)
    real_imgs = dataset["images"]
    real_labels = dataset["labels"]

    if eval_on == "test":
        _, x_eval, _, y_eval = train_test_split(
            real_imgs, real_labels, test_size=test_size, random_state=seed, stratify=real_labels
        )
    elif eval_on == "all":
        x_eval, y_eval = real_imgs, real_labels
    else:
        raise ValueError("eval_on must be 'test' or 'all'.")

    cls_to_idx = {cls_val: idx for idx, cls_val in enumerate(classes)}
    y_eval_idx = np.array([cls_to_idx[int(y)] for y in y_eval], dtype=np.int64)

    x_tensor = torch.tensor(x_eval, dtype=torch.float32, device=device).unsqueeze(1)
    classifier.eval()
    with torch.no_grad():
        preds = classifier(x_tensor).argmax(dim=1).cpu().numpy()

    cas_acc = float((preds == y_eval_idx).mean())
    per_class_acc = {
        int(cls_val): float((preds[y_eval_idx == idx] == idx).mean())
        for idx, cls_val in enumerate(classes)
    }

    return {
        "experiment": cas_info["experiment"],
        "model_type": cas_info["model_type"],
        "cas_accuracy": cas_acc,
        "per_class_acc": per_class_acc,
        "gen_train_acc": cas_info["train_acc"],
        "classes": classes,
    }


def _evaluate_real_cas_oracle(
    classes=(0, 1),
    classifiers_dir="experiments/classifiers",
    test_size=0.3,
    epochs=30,
    batch_size=32,
    lr=1e-3,
    seed=42,
):
    """Trains (or loads cached) CASClassifier on real training digits as upper bound."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = sorted([int(c) for c in classes])
    cls_tag = "_".join(map(str, classes))
    oracle_dir = Path(classifiers_dir) / f"real_oracle_{cls_tag}"
    model_path = oracle_dir / "cas_classifier.pt"
    meta_path = oracle_dir / "cas_metadata.json"

    dataset = load_digits_dataset(classes=classes, normalize=True)
    real_imgs = dataset["images"]
    real_labels = dataset["labels"]

    x_train, x_test, y_train, y_test = train_test_split(
        real_imgs, real_labels, test_size=test_size, random_state=seed, stratify=real_labels
    )

    cls_to_idx = {cls_val: idx for idx, cls_val in enumerate(classes)}
    y_train_idx = np.array([cls_to_idx[int(y)] for y in y_train], dtype=np.int64)
    y_test_idx = np.array([cls_to_idx[int(y)] for y in y_test], dtype=np.int64)

    classifier = CASClassifier(num_classes=len(classes)).to(device)

    if model_path.exists() and meta_path.exists():
        classifier.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        train_acc = meta["train_acc"]
    else:
        torch.manual_seed(seed)
        train_ds = TensorDataset(
            torch.tensor(x_train, dtype=torch.float32).unsqueeze(1),
            torch.tensor(y_train_idx, dtype=torch.long),
        )
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

        optimizer = torch.optim.Adam(classifier.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        classifier.train()
        for _ in range(epochs):
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                loss = criterion(classifier(xb), yb)
                loss.backward()
                optimizer.step()

        classifier.eval()
        with torch.no_grad():
            train_preds = (
                classifier(torch.tensor(x_train, dtype=torch.float32, device=device).unsqueeze(1))
                .argmax(dim=1)
                .cpu()
                .numpy()
            )
        train_acc = float((train_preds == y_train_idx).mean())

        oracle_dir.mkdir(parents=True, exist_ok=True)
        torch.save(classifier.state_dict(), model_path)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump({"classes": classes, "train_acc": train_acc}, f, indent=2)

    classifier.eval()
    with torch.no_grad():
        test_preds = (
            classifier(torch.tensor(x_test, dtype=torch.float32, device=device).unsqueeze(1))
            .argmax(dim=1)
            .cpu()
            .numpy()
        )

    cas_acc = float((test_preds == y_test_idx).mean())
    per_class_acc = {
        int(cls_val): float((test_preds[y_test_idx == idx] == idx).mean())
        for idx, cls_val in enumerate(classes)
    }

    return {
        "experiment": "Real Data (Oracle)",
        "model_type": "real",
        "cas_accuracy": cas_acc,
        "per_class_acc": per_class_acc,
        "gen_train_acc": train_acc,
        "classes": classes,
    }


def benchmark_cas(
    cas_items,
    labels=None,
    include_real_baseline=True,
    classifiers_dir="experiments/classifiers",
    num_samples_per_class=200,
    epochs=30,
    checkpoint_tag="final",
    eval_on="test",
    test_size=0.3,
    seed=42,
):
    """
    Evaluates a list of trained CAS dicts (from train_cas_classifiers) or
    experiment folder names on real digits, prints a summary table, and returns results.
    """
    results = []
    for idx, item in enumerate(cas_items):
        res = evaluate_cas(
            item,
            classifiers_dir=classifiers_dir,
            eval_on=eval_on,
            test_size=test_size,
            seed=seed,
            num_samples_per_class=num_samples_per_class,
            epochs=epochs,
            checkpoint_tag=checkpoint_tag,
        )
        res["display_label"] = labels[idx] if labels is not None else res["experiment"]
        results.append(res)

    if include_real_baseline and results:
        oracle = _evaluate_real_cas_oracle(
            classes=results[0]["classes"],
            classifiers_dir=classifiers_dir,
            test_size=test_size,
            epochs=epochs,
            seed=seed,
        )
        oracle["display_label"] = "Real Data (Oracle)"
        results.append(oracle)

    cls_keys = results[0]["classes"] if results else [0, 1]
    cls_header = " | ".join([f"Acc({c})" for c in cls_keys])
    print(f"\n{'Model':<26} | {'CAS Acc':>8} | {cls_header} | {'Syn Train':>9}")
    print("-" * 72)
    for r in results:
        cls_str = " | ".join([f"{r['per_class_acc'][c]*100:5.1f}%" for c in cls_keys])
        print(
            f"{r['display_label']:<26} | "
            f"{r['cas_accuracy']*100:>7.2f}% | "
            f"{cls_str} | "
            f"{r['gen_train_acc']*100:>8.2f}%"
        )

    return results

def plot_cas_barchart(
    cas_results,
    title="Classifier Accuracy Score (CAS) by Class on Real Digits [0, 1]",
    save_path=None,
):
    """
    Plots grouped bar charts of per-class CAS accuracy (%) for Class 0 and Class 1.
    Classical models use blue/red bars and quantum models use orange/green bars.
    """
    from matplotlib.patches import Patch

    filtered = [r for r in cas_results if r.get("model_type") != "real"]
    if not filtered:
        raise ValueError("No classical or quantum model results available to plot.")

    classes = filtered[0].get("classes", [0, 1])
    c0, c1 = classes[0], classes[1]

    display_labels = [r.get("display_label", r["experiment"]) for r in filtered]
    x = np.arange(len(filtered))
    width = 0.36

    fig, ax = plt.subplots(figsize=(max(8.0, 2.0 * len(filtered)), 5.0))

    has_classical = False
    has_quantum = False

    for idx, r in enumerate(filtered):
        val_c0 = r["per_class_acc"][c0] * 100.0
        val_c1 = r["per_class_acc"][c1] * 100.0

        if r.get("model_type") == "quantum":
            color_c0, color_c1 = "#DD8452", "#55A868"  # Orange and Green
            has_quantum = True
        else:
            color_c0, color_c1 = "#4C72B0", "#C44E52"  # Blue and Red
            has_classical = True

        bar0 = ax.bar(
            x[idx] - width / 2.0,
            val_c0,
            width=width,
            color=color_c0,
            edgecolor="black",
            linewidth=0.6,
        )
        bar1 = ax.bar(
            x[idx] + width / 2.0,
            val_c1,
            width=width,
            color=color_c1,
            edgecolor="black",
            linewidth=0.6,
        )

        ax.text(
            bar0[0].get_x() + bar0[0].get_width() / 2.0,
            val_c0 + 1.5,
            f"{val_c0:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
        ax.text(
            bar1[0].get_x() + bar1[0].get_width() / 2.0,
            val_c1 + 1.5,
            f"{val_c1:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    legend_handles = []
    if has_classical:
        legend_handles.extend(
            [
                Patch(facecolor="#4C72B0", edgecolor="black", label=f"Classical - Class {c0}"),
                Patch(facecolor="#C44E52", edgecolor="black", label=f"Classical - Class {c1}"),
            ]
        )
    if has_quantum:
        legend_handles.extend(
            [
                Patch(facecolor="#DD8452", edgecolor="black", label=f"Quantum - Class {c0}"),
                Patch(facecolor="#55A868", edgecolor="black", label=f"Quantum - Class {c1}"),
            ]
        )

    ax.set_xticks(x)
    ax.set_xticklabels(display_labels, rotation=15, ha="right")
    ax.set_ylabel("Classification Accuracy on Real Digits (%)")
    ax.set_ylim(0.0, 110.0)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=min(4, len(legend_handles)),
        frameon=True,
        fontsize=9,
    )
    ax.set_title(title, pad=34)

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()



def benchmark_entanglement_scaling(
    exp_groups,
    num_generated=256,
    checkpoint_tag="final",
    seed=42,
):
    """
    Evaluates a dictionary of {group_label: [exp_folder_1, exp_folder_2, ...]}
    using Frechet Distance and SSIM, sorts each group by parameter count,
    prints a summary table, and returns grouped results for plotting.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feat_extractor = get_digit_feature_extractor(device=device, seed=42)

    grouped_results = {}
    for group_label, exp_list in exp_groups.items():
        group_rows = [
            evaluate_experiment(
                exp,
                num_generated=num_generated,
                checkpoint_tag=checkpoint_tag,
                seed=seed,
                feature_extractor=feat_extractor,
            )
            for exp in exp_list
        ]
        group_rows.sort(key=lambda r: r["num_params"])
        grouped_results[group_label] = group_rows

    print(
        f"\n{'Entanglement':<18} | {'Params':>6} | {'FD ':>10} | {'SSIM 1-NN':>14} | {'SSIM Proto ':>15} | Experiment"
    )
    print("-" * 100)
    for group_label, rows in grouped_results.items():
        for row in rows:
            print(
                f"{group_label:<18} | "
                f"{row['num_params']:>6} | "
                f"{row['frechet_distance']:>10.4f} | "
                f"{row['ssim_1nn']:>14.4f} | "
                f"{row['ssim_prototype']:>15.4f} | "
                f"{row['experiment']}"
            )

    return grouped_results


def plot_entanglement_parameter_benchmark(
    grouped_results,
    ssim_metric="ssim_1nn",
    title="Quantum Patch-GAN: Parameter Scaling by Entanglement",
    save_path=None,
):
    """
    Plots Frechet Distance (lower is better) and 1-NN SSIM (higher is better)
    vs trainable parameter count, with one curve per entanglement topology.
    """
    markers = ["o", "s", "^", "D", "v", "P"]
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]

    all_params = sorted(
        {
            row["num_params"]
            for rows in grouped_results.values()
            for row in rows
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))

    ssim_subtitle = (
        "Structural Similarity (1-NN SSIM)"
        if ssim_metric == "ssim_1nn"
        else "Structural Similarity (Prototype SSIM)"
    )

    for ax, metric_key, ylabel, sub_title in [
        (
            axes[0],
            "frechet_distance",
            "Frechet Distance (lower is better)",
            "Feature Distribution Quality (FD)",
        ),
        (
            axes[1],
            ssim_metric,
            "SSIM (higher is better)",
            ssim_subtitle,
        ),
    ]:
        for idx, (group_label, rows) in enumerate(grouped_results.items()):
            if not rows:
                continue
            xs = [r["num_params"] for r in rows]
            ys = [r[metric_key] for r in rows]
            ax.plot(
                xs,
                ys,
                marker=markers[idx % len(markers)],
                color=colors[idx % len(colors)],
                linewidth=2.0,
                markersize=7,
                alpha=0.9,
                label=group_label,
            )

        if all_params:
            ax.set_xticks(all_params)
            ax.set_xticklabels([str(p) for p in all_params])

        ax.set_xlabel("Trainable Generator Parameters")
        ax.set_ylabel(ylabel)
        ax.set_title(sub_title)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()

    if title:
        fig.suptitle(title, fontsize=13, y=1.03)

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_noise_sweep_benchmark(
    noiseless_exp,
    noise_exps,
    noise_levels_pct,
    num_generated=128,
    checkpoint_tag="final",
    seed=42,
    ssim_metric="ssim_1nn",
    title="NISQ Noise Sweep: Quality Degradation (0% to 5%)",
    save_path=None,
):
    """
    Evaluates noiseless baseline and noisy SPSA experiments across noise levels (%)
    and plots Frechet Distance and 1-NN SSIM vs noise intensity.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feat_extractor = get_digit_feature_extractor(device=device, seed=42)

    base_res = evaluate_experiment(
        noiseless_exp,
        num_generated=num_generated,
        checkpoint_tag=checkpoint_tag,
        seed=seed,
        feature_extractor=feat_extractor,
    )
    noisy_rows = [
        evaluate_experiment(
            exp,
            num_generated=num_generated,
            checkpoint_tag=checkpoint_tag,
            seed=seed,
            feature_extractor=feat_extractor,
        )
        for exp in noise_exps
    ]

    print(f"\n{'Noise %':>7} | {'FD':>10} | {'SSIM 1-NN':>14} | Experiment")
    print("-" * 72)
    print(f"{'Noiseless':>7} | {base_res['frechet_distance']:>10.4f} | {base_res['ssim_1nn']:>14.4f} | {base_res['experiment']}")
    for lvl, row in zip(noise_levels_pct, noisy_rows):
        print(f"{lvl:>6.1f}% | {row['frechet_distance']:>10.4f} | {row['ssim_1nn']:>14.4f} | {row['experiment']}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ssim_label = "1-NN SSIM (higher is better)" if ssim_metric == "ssim_1nn" else "Prototype SSIM (higher is better)"

    for ax, key, ylabel, sub_title in [
        (axes[0], "frechet_distance", "Frechet Distance (lower is better)", "Feature Distribution Quality (FD)"),
        (axes[1], ssim_metric, ssim_label, "Structural Similarity (SSIM)"),
    ]:
        ys = [r[key] for r in noisy_rows]
        ax.plot(noise_levels_pct, ys, marker="o", linewidth=2.0, markersize=7, color="#DD8452", label="Noisy Quantum (SPSA)")
        ax.axhline(base_res[key], color="#4C72B0", linestyle="--", linewidth=1.6, label="Noiseless Quantum")
        ax.set_xticks(noise_levels_pct)
        ax.set_xlabel("Depolarizing & Readout Error (%)")
        ax.set_ylabel(ylabel)
        ax.set_title(sub_title)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()

    if title:
        fig.suptitle(title, fontsize=13, y=1.03)
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    return {"noiseless": base_res, "noisy": noisy_rows}


def plot_fake_backends_benchmark(
    noiseless_exp,
    fake_backend_exps,
    backend_labels,
    num_generated=128,
    checkpoint_tag="final",
    seed=42,
    ssim_metric="ssim_1nn",
    title="IBM FakeBackends Comparison vs Noiseless Baseline",
    save_path=None,
):
    """
    Evaluates noiseless baseline and experiments trained/run on IBM FakeBackends
    and plots side-by-side bar charts for Frechet Distance and 1-NN SSIM.
    """
    all_exps = [noiseless_exp] + list(fake_backend_exps)
    all_labels = ["Noiseless"] + list(backend_labels)
    return plot_ablation_comparison(
        exp_names=all_exps,
        labels=all_labels,
        num_generated=num_generated,
        checkpoint_tag=checkpoint_tag,
        seed=seed,
        ssim_metric=ssim_metric,
        title=title,
        save_path=save_path,
    )