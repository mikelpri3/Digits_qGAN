from datetime import datetime
from pathlib import Path
from scripts.models.classical_generator import create_experiment_folder, count_parameters
from scripts.models.classical_generator import count_parameters
import torch
import torch.nn as nn



class ClassicalDiscriminator(nn.Module):
    """
    Lightweight 2D CNN Discriminator for 8x8 grayscale images.
    Uses 3x3 convolutions to capture spatial correlations across 2x2 patch boundaries.
    """

    def __init__(
        self,
        image_size=8,
        in_channels=1,
        conv_channels=(8, 16),
        leaky_relu_slope=0.2,
        dropout_p=0.0,
        use_batchnorm=False,
        conditional=False,
        num_classes=2,
        class_embed_dim=1,
    ):
        super().__init__()

        self.image_size = image_size
        self.in_channels = in_channels
        self.conv_channels = list(conv_channels)
        self.leaky_relu_slope = leaky_relu_slope
        self.dropout_p = dropout_p
        self.use_batchnorm = use_batchnorm
        self.conditional = conditional
        self.num_classes = num_classes
        self.class_embed_dim = class_embed_dim

        # Store architecture configuration for reproducibility and checkpointing
        self.config = {
            "image_size": self.image_size,
            "in_channels": self.in_channels,
            "conv_channels": self.conv_channels,
            "leaky_relu_slope": self.leaky_relu_slope,
            "dropout_p": self.dropout_p,
            "use_batchnorm": self.use_batchnorm,
            "conditional": self.conditional,
            "num_classes": self.num_classes,
            "class_embed_dim": self.class_embed_dim,
        }

        if self.conditional:
            self.class_embedding = nn.Embedding(self.num_classes, self.class_embed_dim)
            total_in_channels = self.in_channels + self.class_embed_dim
        else:
            self.class_embedding = None
            total_in_channels = self.in_channels

        # Build convolutional feature extractor with 3x3 kernels
        layers = []
        current_channels = total_in_channels
        current_spatial_size = self.image_size

        for idx, out_channels in enumerate(self.conv_channels):
            # Downsample with stride=2 while spatial resolution allows it
            stride = 2 if current_spatial_size >= 2 else 1
            layers.append(
                nn.Conv2d(
                    current_channels,
                    out_channels,
                    kernel_size=3,
                    stride=stride,
                    padding=1,
                )
            )
            if self.use_batchnorm and idx > 0:
                layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.LeakyReLU(self.leaky_relu_slope, inplace=True))
            if self.dropout_p > 0.0:
                layers.append(nn.Dropout2d(self.dropout_p))

            current_channels = out_channels
            if stride == 2:
                current_spatial_size = (current_spatial_size + 1) // 2

        self.features = nn.Sequential(*layers)

        # Compute flattened feature dimension dynamically
        with torch.no_grad():
            dummy = torch.zeros(1, total_in_channels, self.image_size, self.image_size)
            flat_dim = self.features(dummy).view(1, -1).size(1)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, 1),
            nn.Sigmoid(),  # Probability that input image is real
        )

    def forward(self, x, labels=None):
        """
        Evaluates a batch of 8x8 images and outputs real/fake probabilities.

        Parameters:
        -----------
        x : torch.Tensor
            Images of shape (batch_size, 1, 8, 8) or (batch_size, 8, 8).
        labels : torch.Tensor, optional
            Integer class labels of shape (batch_size,) when conditional=True.

        Returns:
        --------
        torch.Tensor
            Probabilities of shape (batch_size, 1) in (0, 1).
        """
        if x.ndim == 3:
            x = x.unsqueeze(1)

        if self.conditional:
            if labels is None:
                raise ValueError("Class labels must be provided when conditional=True.")
            batch_size, _, h, w = x.shape
            class_emb = self.class_embedding(labels.long())
            class_map = class_emb.view(batch_size, self.class_embed_dim, 1, 1).expand(
                -1, -1, h, w
            )
            x = torch.cat([x, class_map], dim=1)

        features = self.features(x)
        return self.classifier(features)


def create_discriminator(
    image_size=8,
    in_channels=1,
    conv_channels=(8, 16),
    leaky_relu_slope=0.2,
    dropout_p=0.0,
    use_batchnorm=False,
    conditional=False,
    num_classes=2,
    class_embed_dim=1,
):
    """
    Factory function that builds and returns a ClassicalDiscriminator
    configured with the given parameters.
    """
    return ClassicalDiscriminator(
        image_size=image_size,
        in_channels=in_channels,
        conv_channels=conv_channels,
        leaky_relu_slope=leaky_relu_slope,
        dropout_p=dropout_p,
        use_batchnorm=use_batchnorm,
        conditional=conditional,
        num_classes=num_classes,
        class_embed_dim=class_embed_dim,
    )


# Standalone test block
if __name__ == "__main__":
    disc = create_discriminator(conv_channels=(8, 16), conditional=False)
    disc_cond = create_discriminator(
        conv_channels=(8, 16), conditional=True, num_classes=2
    )

    sample_imgs = torch.rand(4, 1, 8, 8)
    sample_labels = torch.tensor([0, 1, 0, 1])

    out = disc(sample_imgs)
    out_cond = disc_cond(sample_imgs, labels=sample_labels)

    print(f"Standard Discriminator    -> Output shape: {out.shape}, Params: {count_parameters(disc)}")
    print(f"Conditional Discriminator -> Output shape: {out_cond.shape}, Params: {count_parameters(disc_cond)}")