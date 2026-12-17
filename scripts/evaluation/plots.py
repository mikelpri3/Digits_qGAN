# Code for plots

import matplotlib.pyplot as plt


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