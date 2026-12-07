import numpy as np
import matplotlib.pyplot as plt


def split_dataset_into_patches(dataset, patch_size=2):
    """
    Splits each image in the dataset into non-overlapping spatial patches
    and stores them in a new patch-level dataset dictionary.

    Parameters:
    -----------
    dataset : dict
        Dictionary returned by load_digits_dataset() containing:
        - "images": np.ndarray of shape (N, H, W)
        - "labels": np.ndarray of shape (N,)
    patch_size : int
        Height and width of each square patch (default is 2 for 2x2 patches).

    Returns:
    --------
    dict
        Patch dataset dictionary containing:
        - "patches": np.ndarray of shape (N * num_patches, patch_size, patch_size)
        - "classes": np.ndarray of shape (N * num_patches,)
        - "image_ids": np.ndarray of shape (N * num_patches,)
        - "positions": np.ndarray of shape (N * num_patches,), row-major indices 0..15
        - "grid_shape": tuple (grid_rows, grid_cols)
    """
    images = dataset["images"]
    labels = dataset["labels"]

    num_images, height, width = images.shape
    if height % patch_size != 0 or width % patch_size != 0:
        raise ValueError(
            f"Image shape ({height}, {width}) must be divisible by patch_size={patch_size}."
        )

    grid_rows = height // patch_size
    grid_cols = width // patch_size
    num_patches_per_image = grid_rows * grid_cols

    # Reshape and transpose to extract non-overlapping patches in row-major order:
    # (N, grid_rows, patch_size, grid_cols, patch_size) -> (N, grid_rows, grid_cols, patch_size, patch_size)
    patches = images.reshape(num_images, grid_rows, patch_size, grid_cols, patch_size)
    patches = patches.transpose(0, 1, 3, 2, 4)
    patches = patches.reshape(num_images * num_patches_per_image, patch_size, patch_size)

    # Create metadata arrays aligned with each extracted patch
    classes = np.repeat(labels, num_patches_per_image)
    image_ids = np.repeat(np.arange(num_images, dtype=np.int64), num_patches_per_image)
    positions = np.tile(np.arange(num_patches_per_image, dtype=np.int64), num_images)

    return {
        "patches": patches,
        "classes": classes,
        "image_ids": image_ids,
        "positions": positions,
        "grid_shape": (grid_rows, grid_cols),
    }


def plot_patches_by_id(patch_dataset, image_id):
    """
    Plots all patches belonging to a given image_id using matplotlib,
    ordered by their spatial position.

    Parameters:
    -----------
    patch_dataset : dict
        Dictionary returned by split_dataset_into_patches().
    image_id : int
        ID of the original image whose patches will be plotted.
    """
    mask = patch_dataset["image_ids"] == image_id
    if not np.any(mask):
        raise ValueError(f"No patches found for image_id={image_id}.")

    patches = patch_dataset["patches"][mask]
    positions = patch_dataset["positions"][mask]
    classes = patch_dataset["classes"][mask]

    # Sort patches explicitly by their spatial position
    sort_order = np.argsort(positions)
    patches = patches[sort_order]
    positions = positions[sort_order]
    digit_class = classes[0]

    grid_rows, grid_cols = patch_dataset.get("grid_shape", (4, 4))

    fig, axes = plt.subplots(
        grid_rows,
        grid_cols,
        figsize=(2.0 * grid_cols, 2.2 * grid_rows + 0.6),
    )
    axes = np.atleast_1d(axes).ravel()

    for ax, patch, pos in zip(axes, patches, positions):
        ax.imshow(patch, cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_title(f"Pos: {pos}", pad=5)
        ax.axis("off")

    for ax in axes[len(patches):]:
        ax.axis("off")

    fig.suptitle(
        f"Patches for Image ID: {image_id} (Class: {digit_class})",
        fontsize=13,
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93], h_pad=1.2, w_pad=0.8)
    plt.show()


# Standalone test block
if __name__ == "__main__":
    from data_utils import load_digits_dataset

    dataset = load_digits_dataset()
    patch_dataset = split_dataset_into_patches(dataset, patch_size=2)

    print(f"Total patches: {patch_dataset['patches'].shape}")
    print(f"Classes shape: {patch_dataset['classes'].shape}")
    print(f"Image IDs shape: {patch_dataset['image_ids'].shape}")
    print(f"Positions shape: {patch_dataset['positions'].shape}")

    # Plot all 16 ordered patches for image_id = 0
    plot_patches_by_id(patch_dataset, image_id=0)