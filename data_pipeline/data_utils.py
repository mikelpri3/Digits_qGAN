import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits


def load_digits_dataset(classes=None, normalize=True):
    """
    Loads the 8x8 handwritten digits dataset from scikit-learn (load_digits).

    Parameters:
    -----------
    classes : list[int] or int, optional
        Digit or list of digits to filter (e.g., 0, or [0, 1]).
        If None, loads all 10 classes (0-9).
    normalize : bool
        If True, normalizes pixel intensities from [0, 16] to [0, 1].

    Returns:
    --------
    dict
        Dictionary containing:
        - "images": np.ndarray of shape (N, 8, 8) as float32
        - "labels": np.ndarray of shape (N,) as int64
    """
    digits = load_digits()
    images = digits.images.astype(np.float32)
    labels = digits.target.astype(np.int64)

    if normalize:
        # Original load_digits pixel values are in the range [0, 16]
        images = (images / 8.0) - 1.0  # Normalize to [-1, 1]

    if classes is not None:
        if isinstance(classes, int):
            classes = [classes]
        mask = np.isin(labels, classes)
        images = images[mask]
        labels = labels[mask]

    return {
        "images": images,
        "labels": labels
    }


def plot_random_images(dataset, digit_class=None, num_images=8, seed=None):
    """
    Plots random images from the dataset using matplotlib.

    Parameters:
    -----------
    dataset : dict
        Dictionary returned by load_digits_dataset() with keys "images" and "labels".
    digit_class : int, optional
        Specific digit class to plot (0-9). If None, samples from all available classes.
    num_images : int
        Number of random images to display.
    seed : int, optional
        Random seed for reproducibility.
    """
    images = dataset["images"]
    labels = dataset["labels"]

    # Filter indices by class if a specific digit is provided
    if digit_class is not None:
        available_indices = np.where(labels == digit_class)[0]
        if len(available_indices) == 0:
            raise ValueError(f"No images found for digit class '{digit_class}' in the dataset.")
    else:
        available_indices = np.arange(len(labels))

    # Randomly sample indices without replacement
    rng = np.random.default_rng(seed)
    n_to_plot = min(num_images, len(available_indices))
    selected_indices = rng.choice(available_indices, size=n_to_plot, replace=False)

    # Set up subplot grid with extra vertical space for titles
    cols = min(4, n_to_plot)
    rows = int(np.ceil(n_to_plot / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.2 * cols, 2.5 * rows + 0.5))
    axes = np.atleast_1d(axes).ravel()

    for ax, idx in zip(axes, selected_indices):
        ax.imshow(images[idx], cmap="gray", vmin=-1.0, vmax=1.0)
        ax.set_title(f"Class: {labels[idx]}", pad=6)
        ax.axis("off")

    # Hide unused subplots if the grid is not completely filled
    for ax in axes[n_to_plot:]:
        ax.axis("off")

    title = (
        f"Random Samples - Class {digit_class}"
        if digit_class is not None
        else "Random Samples (All Classes)"
    )
    fig.suptitle(title, fontsize=13, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93], h_pad=1.5)
    plt.show()


# Standalone test block
if __name__ == "__main__":
    dataset = load_digits_dataset()
    print(f"Loaded images: {dataset['images'].shape}, Range: [{dataset['images'].min()}, {dataset['images'].max()}]")

    # Example 1: Plot only images of digit 0
    plot_random_images(dataset, digit_class=0, num_images=8, seed=42)

    # Example 2: Plot random images from any class
    plot_random_images(dataset, digit_class=None, num_images=8, seed=42)