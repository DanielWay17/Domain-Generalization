"""
Generator and Discriminator networks for ICRL GAN framework.

Generator: Creates fake causal factors G(z) from noise z ~ N(0,1)
Discriminator: Distinguishes between real causal factors r and fake G(z)
"""

import torch
import torch.nn as nn


class Generator(nn.Module):
    """
    Generator network that produces fake causal factors from noise.

    Args:
        noise_dim: Dimension of input noise z
        feature_dim: Dimension of output causal factors (should match encoder output)
        hidden_dims: List of hidden layer dimensions
    """

    def __init__(self, noise_dim=100, feature_dim=512, hidden_dims=None):
        super(Generator, self).__init__()

        if hidden_dims is None:
            hidden_dims = [256, 512]

        layers = []
        in_dim = noise_dim

        for hidden_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(in_dim, hidden_dim),
                    nn.BatchNorm1d(hidden_dim),
                    nn.ReLU(inplace=True),
                ]
            )
            in_dim = hidden_dim

        # Final layer to output features
        layers.append(nn.Linear(in_dim, feature_dim))

        self.model = nn.Sequential(*layers)
        self.noise_dim = noise_dim
        self.feature_dim = feature_dim

    def forward(self, z):
        """
        Args:
            z: Noise tensor of shape (batch, noise_dim)

        Returns:
            fake: Fake causal factors of shape (batch, feature_dim)
        """
        return self.model(z)

    def sample_noise(self, batch_size, device="cuda"):
        """Sample noise from standard normal distribution."""
        return torch.randn(batch_size, self.noise_dim, device=device)


class Discriminator(nn.Module):
    """
    Discriminator/Critic network that distinguishes real from fake causal factors.

    Args:
        feature_dim: Dimension of input causal factors
        hidden_dims: List of hidden layer dimensions
        gan_type: 'vanilla' for sigmoid output, 'wgan'/'wgan_gp' for linear output
    """

    def __init__(self, feature_dim=512, hidden_dims=None, gan_type="vanilla"):
        super(Discriminator, self).__init__()

        if hidden_dims is None:
            hidden_dims = [512, 256]

        layers = []
        in_dim = feature_dim

        for hidden_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(in_dim, hidden_dim),
                    nn.LeakyReLU(0.2, inplace=True),
                    nn.Dropout(0.3),
                ]
            )
            in_dim = hidden_dim

        # Final layer
        layers.append(nn.Linear(in_dim, 1))

        # For vanilla GAN, we don't add sigmoid here
        # (using BCEWithLogitsLoss which includes sigmoid)
        # For WGAN, output is unbounded (no activation)

        self.model = nn.Sequential(*layers)
        self.gan_type = gan_type

    def forward(self, features):
        """
        Args:
            features: Causal factors of shape (batch, feature_dim)

        Returns:
            scores: Discriminator scores of shape (batch, 1)
                    - For vanilla: logits (pre-sigmoid)
                    - For WGAN: unbounded critic scores
        """
        return self.model(features)
