"""
GAN Loss Utilities for ICRL Framework

This module implements pluggable GAN variants (Vanilla, WGAN, WGAN-GP) and
associated loss functions for the ICRL domain generalization framework.

Based on:
- Vanilla GAN: Standard adversarial loss with BCE
- WGAN: Wasserstein distance-based critic
- WGAN-GP: WGAN with gradient penalty regularization
"""

import torch
import torch.nn.functional as F


class GANLossHelper:
    """
    Unified GAN loss helper supporting three variants:
    - vanilla: Standard GAN with binary cross-entropy
    - wgan: Wasserstein GAN with critic
    - wgan_gp: Wasserstein GAN with gradient penalty

    Args:
        gan_type: One of ['vanilla', 'wgan', 'wgan_gp']
        lambda_gp: Weight for gradient penalty term (only used for wgan_gp)
    """

    def __init__(self, gan_type="vanilla", lambda_gp=10.0):
        assert gan_type in [
            "vanilla",
            "wgan",
            "wgan_gp",
        ], f"gan_type must be one of ['vanilla', 'wgan', 'wgan_gp'], got {gan_type}"
        self.gan_type = gan_type
        self.lambda_gp = lambda_gp

    def discriminator_loss(self, D, real, fake):
        """
        Compute discriminator/critic loss.

        Args:
            D: Discriminator/critic network
            real: Real causal factors r = g(x) from representation extractor
            fake: Fake causal factors G(z) from generator

        Returns:
            loss: Scalar discriminator loss
            components: Dictionary with loss components for logging
        """
        D_real = D(real)
        D_fake = D(fake.detach())  # Detach to avoid backprop through generator

        if self.gan_type == "vanilla":
            # Vanilla GAN: BCE loss
            # L = E[log D(r)] + E[log(1 - D(G(z)))]
            real_labels = torch.ones_like(D_real)
            fake_labels = torch.zeros_like(D_fake)
            loss_real = F.binary_cross_entropy_with_logits(D_real, real_labels)
            loss_fake = F.binary_cross_entropy_with_logits(D_fake, fake_labels)
            loss = loss_real + loss_fake
            return loss, {
                "loss_real": loss_real.item(),
                "loss_fake": loss_fake.item(),
                "D_real": torch.sigmoid(D_real).mean().item(),
                "D_fake": torch.sigmoid(D_fake).mean().item(),
            }

        # WGAN-style losses: critic outputs raw scores
        # L = E[D(G(z))] - E[D(r)]
        wasserstein = torch.mean(D_fake) - torch.mean(D_real)

        if self.gan_type == "wgan":
            return wasserstein, {
                "wasserstein": wasserstein.item(),
                "D_real": D_real.mean().item(),
                "D_fake": D_fake.mean().item(),
            }

        # WGAN-GP: add gradient penalty
        # L = E[D(G(z))] - E[D(r)] + λ * E[||∇D(r̂)||²]
        batch_size = real.size(0)

        # Sample random interpolation coefficients
        alpha = torch.rand(batch_size, 1, device=real.device)

        # Handle different tensor shapes (features might be multi-dimensional)
        while alpha.dim() < real.dim():
            alpha = alpha.unsqueeze(-1)

        # Interpolate between real and fake
        interpolated = alpha * real + (1 - alpha) * fake.detach()
        interpolated.requires_grad_(True)

        # Compute discriminator output on interpolated samples
        D_interpolated = D(interpolated)

        # Compute gradients w.r.t. interpolated samples
        gradients = torch.autograd.grad(
            outputs=D_interpolated,
            inputs=interpolated,
            grad_outputs=torch.ones_like(D_interpolated),
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]

        # Compute gradient penalty: (||∇D(r̂)|| - 1)²
        # Enforce soft Lipschitz constraint by penalizing deviations from 1
        gradients = gradients.view(batch_size, -1)
        grad_norm = gradients.norm(2, dim=1)
        grad_penalty = self.lambda_gp * ((grad_norm - 1) ** 2).mean()

        loss = wasserstein + grad_penalty

        return loss, {
            "wasserstein": wasserstein.item(),
            "grad_penalty": grad_penalty.item(),
            "grad_norm": grad_norm.mean().item(),
            "D_real": D_real.mean().item(),
            "D_fake": D_fake.mean().item(),
        }

    def generator_loss(self, D_fake):
        """
        Compute generator loss.

        Args:
            D_fake: Discriminator output on fake samples D(G(z))

        Returns:
            loss: Scalar generator loss
        """
        if self.gan_type == "vanilla":
            # Non-saturating generator loss: E[log D(G(z))]
            # Equivalent to fooling discriminator with real labels
            real_labels = torch.ones_like(D_fake)
            return F.binary_cross_entropy_with_logits(D_fake, real_labels)

        # WGAN/WGAN-GP: maximize critic score = minimize negative
        # L = -E[D(G(z))]
        return -torch.mean(D_fake)


def normal_loss(features, mu0=0.0):
    """
    Compute Normal distribution regularization loss.

    Encourages generated features to follow N(mu0, 1) distribution.
    L_Normal = 0.5 * ((μ_G - μ_0)² + (σ_G - 1)²)

    Args:
        features: Generated features G(z), shape (batch, dim, ...)
        mu0: Target mean (default: 0.0)

    Returns:
        loss: Scalar normal loss
    """
    # Compute statistics over batch dimension
    # Keep feature dimensions for element-wise loss
    if features.dim() == 2:
        # Shape: (batch, features)
        mu_G = features.mean(dim=0)
        sigma_G = features.std(dim=0, unbiased=False) + 1e-8
    else:
        # Shape: (batch, features, ...) - flatten spatial dimensions
        features_flat = features.view(features.size(0), features.size(1), -1)
        mu_G = features_flat.mean(dim=(0, 2))
        sigma_G = features_flat.std(dim=(0, 2), unbiased=False) + 1e-8

    # Compute loss
    mu_target = torch.full_like(mu_G, float(mu0))
    loss = 0.5 * ((mu_G - mu_target) ** 2 + (sigma_G - 1.0) ** 2)

    return loss.mean()


def lid_loss(L_gan, features, beta=1.0, mu0=0.0):
    """
    Compute lid (identity) loss combining GAN and Normal losses.

    L_lid = L_GAN + β * L_Normal

    Args:
        L_gan: Scalar GAN loss (from generator_loss)
        features: Generated features G(z)
        beta: Weight for Normal loss
        mu0: Target mean for Normal loss

    Returns:
        loss: Scalar lid loss
        components: Dictionary with loss components
    """
    L_normal = normal_loss(features, mu0=mu0)
    loss = L_gan + beta * L_normal

    return loss, {
        "L_gan": L_gan.item() if torch.is_tensor(L_gan) else L_gan,
        "L_normal": L_normal.item(),
        "L_lid": loss.item(),
    }


def total_icrl_loss(L_cls_sup, L_cls_inf, L_fac, L_lid):
    """
    Combine all components into total ICRL objective.

    L_total = L_cls^sup + L_cls^inf + L_Fac + L_lid

    Args:
        L_cls_sup: Supervised classification loss
        L_cls_inf: Inference classification loss
        L_fac: Factorization loss
        L_lid: Lid loss (GAN + Normal)

    Returns:
        loss: Scalar total loss
    """
    return L_cls_sup + L_cls_inf + L_fac + L_lid
