from datetime import datetime
from pathlib import Path
import yaml
import torch
import torch.nn as nn

from data_pipeline.patch_splitting import reassemble_patches


def _get_activation(name):
    """Returns a PyTorch activation layer by name."""
    activations = {
        "relu": nn.ReLU(),
        "leaky_relu": nn.LeakyReLU(0.2),
        "tanh": nn.Tanh(),
        "gelu": nn.GELU(),
    }
    key = name.lower()
    if key not in activations:
        raise ValueError(
            f"Unsupported activation '{name}'. Choose from {list(activations.keys())}."
        )
    return activations[key]


class ClassicalPatchGenerator(nn.Module):
    """
    Classical Patch-GAN Generator baseline.
    Generates 16 non-overlapping 2x2 patches and reassembles them into an 8x8 image.
    Supports both independent sub-generators and a coordinate-conditioned shared sub-generator.
    """

    def __init__(
        self,
        latent_dim=4,
        patch_size=2,
        grid_shape=(4, 4),
        hidden_dims=(4,),
        activation="leaky_relu",
        weight_sharing=False,
        conditional=False,
        num_classes=2,
        class_embed_dim=2,
    ):
        super().__init__()

        self.latent_dim = latent_dim
        self.patch_size = patch_size
        self.grid_shape = tuple(grid_shape)
        self.hidden_dims = list(hidden_dims)
        self.activation_name = activation
        self.weight_sharing = weight_sharing
        self.conditional = conditional
        self.num_classes = num_classes
        self.class_embed_dim = class_embed_dim
        

        self.num_patches = self.grid_shape[0] * self.grid_shape[1]
        self.patch_pixels = self.patch_size * self.patch_size

        # Store architecture configuration for reproducibility and checkpointing
        self.config = {
            "latent_dim": self.latent_dim,
            "patch_size": self.patch_size,
            "grid_shape": list(self.grid_shape),
            "hidden_dims": self.hidden_dims,
            "activation": self.activation_name,
            "weight_sharing": self.weight_sharing,
            "conditional": self.conditional,
            "num_classes": self.num_classes,
            "class_embed_dim": self.class_embed_dim,
        }

        if self.conditional:
            self.class_embedding = nn.Embedding(self.num_classes, self.class_embed_dim)
            cond_dim = self.class_embed_dim
        else:
            self.class_embedding = None
            cond_dim = 0

        if self.weight_sharing:
            # Register normalized 2D patch coordinates in [-1, 1] as a non-trainable buffer
            coords = self._build_patch_coordinates(self.grid_shape)
            self.register_buffer("patch_coords", coords)
            input_dim = self.latent_dim + cond_dim + 2
            self.shared_sub_generator = self._build_sub_generator(
                input_dim, self.patch_pixels
            )
        else:
            input_dim = self.latent_dim + cond_dim
            self.sub_generators = nn.ModuleList(
                [
                    self._build_sub_generator(input_dim, self.patch_pixels)
                    for _ in range(self.num_patches)
                ]
            )

    def _build_sub_generator(self, input_dim, output_dim):
        """Builds a lightweight MLP sub-generator for a single patch."""
        layers = []
        in_features = input_dim

        for hidden_dim in self.hidden_dims:
            layers.append(nn.Linear(in_features, hidden_dim))
            layers.append(_get_activation(self.activation_name))
            in_features = hidden_dim

        layers.append(nn.Linear(in_features, output_dim))
        layers.append(nn.Sigmoid())  # Outputs in [0, 1] matching normalized dataset
        return nn.Sequential(*layers)

    @staticmethod
    def _build_patch_coordinates(grid_shape):
        """Creates normalized (row, col) coordinates in [-1, 1] for each patch."""
        grid_rows, grid_cols = grid_shape
        row_coords = (
            torch.linspace(-1.0, 1.0, steps=grid_rows)
            if grid_rows > 1
            else torch.zeros(1)
        )
        col_coords = (
            torch.linspace(-1.0, 1.0, steps=grid_cols)
            if grid_cols > 1
            else torch.zeros(1)
        )
        grid_r, grid_c = torch.meshgrid(row_coords, col_coords, indexing="ij")
        return torch.stack([grid_r.reshape(-1), grid_c.reshape(-1)], dim=1)

    def forward(self, z, labels=None):
        """
        Generates a batch of 8x8 grayscale images from latent noise z.

        Parameters:
        -----------
        z : torch.Tensor
            Latent noise tensor of shape (batch_size, latent_dim).
        labels : torch.Tensor, optional
            Integer class labels of shape (batch_size,) when conditional=True.

        Returns:
        --------
        torch.Tensor
            Generated images of shape (batch_size, 1, 8, 8) in [0, 1].
        """
        batch_size = z.size(0)

        if self.conditional:
            if labels is None:
                raise ValueError("Class labels must be provided when conditional=True.")
            class_emb = self.class_embedding(labels.long())
            cond_input = torch.cat([z, class_emb], dim=1)
        else:
            cond_input = z

        if self.weight_sharing:
            # Expand latent vector and patch coordinates to (batch_size, num_patches, dim)
            expanded_input = cond_input.unsqueeze(1).expand(-1, self.num_patches, -1)
            expanded_coords = self.patch_coords.unsqueeze(0).expand(batch_size, -1, -1)
            sub_input = torch.cat([expanded_input, expanded_coords], dim=-1)
            patches = self.shared_sub_generator(sub_input)
            patches = patches.view(
                batch_size, self.num_patches, self.patch_size, self.patch_size
            )
        else:
            patch_list = [
                sub_gen(cond_input).view(batch_size, self.patch_size, self.patch_size)
                for sub_gen in self.sub_generators
            ]
            patches = torch.stack(patch_list, dim=1)

        images = reassemble_patches(patches, grid_shape=self.grid_shape)
        return images.unsqueeze(1)


def create_classical_generator(
    latent_dim=4,
    patch_size=2,
    grid_shape=(4, 4),
    hidden_dims=(4,),
    activation="leaky_relu",
    weight_sharing=False,
    conditional=False,
    num_classes=2,
    class_embed_dim=2,
):
    """
    Factory function that builds and returns a ClassicalPatchGenerator
    configured with the given parameters.
    """
    return ClassicalPatchGenerator(
        latent_dim=latent_dim,
        patch_size=patch_size,
        grid_shape=grid_shape,
        hidden_dims=hidden_dims,
        activation=activation,
        weight_sharing=weight_sharing,
        conditional=conditional,
        num_classes=num_classes,
        class_embed_dim=class_embed_dim,
    )


def count_parameters(model):
    """Returns the total number of trainable parameters in a PyTorch model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def create_experiment_folder(base_path, name, timestamp_format="%d%m%Y_%H%M"):
    """
    Creates a directory inside base_path named '<name>_<timestamp>'.
    By default, the timestamp follows DayMonthYear_HourMinute (DDMMYYYY_HHMM).

    Parameters:
    -----------
    base_path : str or Path
        Root directory (e.g., "experiments/generators/classical").
    name : str
        Descriptive prefix for the run/model folder.
    timestamp_format : str
        strftime format string (default "%d%m%Y_%H%M" -> DDMMYYYY_HHMM).

    Returns:
    --------
    Path
        Path object pointing to the newly created directory.
    """
    timestamp = datetime.now().strftime(timestamp_format)
    clean_name = name.strip().replace(" ", "_")
    folder_name = f"{clean_name}_{timestamp}" if clean_name else timestamp

    folder_path = Path(base_path) / folder_name
    folder_path.mkdir(parents=True, exist_ok=True)
    return folder_path

def load_config(config_path):
    """Loads a YAML configuration file and returns it as a dictionary."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_config(config, folder_path, filename="config.yaml"):
    """Saves a configuration dictionary as a YAML file inside folder_path."""
    out_path = Path(folder_path) / filename
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    return out_path

# Standalone test block
if __name__ == "__main__":
    gen_independent = create_classical_generator(
        latent_dim=4,
        hidden_dims=(4,),
        weight_sharing=False,
        conditional=False,
    )
    gen_shared = create_classical_generator(
        latent_dim=4,
        hidden_dims=(16, 16),
        weight_sharing=True,
        conditional=True,
        num_classes=2,
    )

    z_sample = torch.randn(5, 4)
    labels_sample = torch.tensor([0, 1, 0, 1, 0])

    out_ind = gen_independent(z_sample)
    out_shared = gen_shared(z_sample, labels=labels_sample)

    print(f"Independent Generator -> Output shape: {out_ind.shape}, Params: {count_parameters(gen_independent)}")
    print(f"Shared Generator      -> Output shape: {out_shared.shape}, Params: {count_parameters(gen_shared)}")