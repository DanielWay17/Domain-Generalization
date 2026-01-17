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

    Architecture dynamically adapts based on gan_type:
    - vanilla: BatchNorm + Dropout (standard GAN training)
    - wgan: LayerNorm, no Dropout (weight clipping mode)
    - wgan_gp: LayerNorm, no Dropout (gradient penalty mode)

    Args:
        feature_dim: Dimension of input causal factors
        hidden_dims: List of hidden layer dimensions
        gan_type: 'vanilla', 'wgan', or 'wgan_gp'
    """

    def __init__(self, feature_dim=512, hidden_dims=None, gan_type="vanilla"):
        super(Discriminator, self).__init__()

        if hidden_dims is None:
            hidden_dims = [512, 256]

        layers = []
        in_dim = feature_dim

        for hidden_dim in hidden_dims:
            # Linear layer
            layers.append(nn.Linear(in_dim, hidden_dim))

            # Normalization Strategy (adapts to gan_type)
            if gan_type == "vanilla":
                # Vanilla GAN: BatchNorm is acceptable and helps convergence
                layers.append(nn.BatchNorm1d(hidden_dim))
            else:
                # WGAN / WGAN-GP: Must NOT use BatchNorm (breaks Lipschitz constraint)
                # LayerNorm is the recommended alternative for stable training
                layers.append(nn.LayerNorm(hidden_dim))

            # Activation
            layers.append(nn.LeakyReLU(0.2, inplace=True))

            # Dropout Strategy
            if gan_type == "vanilla":
                # Vanilla GAN: Dropout helps prevent overfitting
                layers.append(nn.Dropout(0.3))
            # WGAN/WGAN-GP: No Dropout (interferes with gradient penalty calculation)

            in_dim = hidden_dim

        # Final layer (linear output for all types)
        # - Vanilla: logits fed to BCEWithLogitsLoss (sigmoid included in loss)
        # - WGAN/WGAN-GP: unbounded critic scores
        layers.append(nn.Linear(in_dim, 1))

        self.model = nn.Sequential(*layers)
        self.gan_type = gan_type

    def forward(self, features):
        """
        Args:
            features: Causal factors of shape (batch, feature_dim)

        Returns:
            scores: Discriminator scores of shape (batch, 1)
                    - For vanilla: logits (pre-sigmoid)
                    - For WGAN/WGAN-GP: unbounded critic scores
        """
        return self.model(features)
