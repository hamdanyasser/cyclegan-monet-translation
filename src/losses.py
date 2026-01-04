"""
Loss functions for CycleGAN training.

Includes:
- LSGAN (Least Squares GAN) adversarial loss for stability
- Cycle consistency loss (L1)
- Identity loss (L1)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GANLoss(nn.Module):
    """
    GAN loss using Least Squares (LSGAN).

    LSGAN uses MSE loss instead of BCE, which provides:
    - More stable training
    - Better gradient flow
    - Higher quality generated images

    Loss formulation:
        For real images: (D(x) - 1)^2
        For fake images: D(G(z))^2

    Args:
        target_real_label: Label value for real images (default: 1.0)
        target_fake_label: Label value for fake images (default: 0.0)
    """

    def __init__(
        self,
        target_real_label: float = 1.0,
        target_fake_label: float = 0.0
    ):
        super().__init__()

        self.register_buffer('real_label', torch.tensor(target_real_label))
        self.register_buffer('fake_label', torch.tensor(target_fake_label))
        self.loss = nn.MSELoss()

    def get_target_tensor(self, prediction: torch.Tensor, is_real: bool) -> torch.Tensor:
        """
        Create target tensor with same shape as prediction.

        Args:
            prediction: Discriminator output
            is_real: Whether target should be real or fake label

        Returns:
            Target tensor filled with appropriate label value
        """
        if is_real:
            target_tensor = self.real_label
        else:
            target_tensor = self.fake_label
        return target_tensor.expand_as(prediction)

    def forward(self, prediction: torch.Tensor, is_real: bool) -> torch.Tensor:
        """
        Calculate GAN loss.

        Args:
            prediction: Discriminator output
            is_real: Whether this is for real or fake images

        Returns:
            LSGAN loss value
        """
        target = self.get_target_tensor(prediction, is_real)
        return self.loss(prediction, target)


def cycle_consistency_loss(real: torch.Tensor, reconstructed: torch.Tensor) -> torch.Tensor:
    """
    Calculate cycle consistency loss (L1).

    Ensures that translating an image to the other domain and back
    results in the original image: x -> G(x) -> F(G(x)) ≈ x

    Args:
        real: Original input image
        reconstructed: Image after full cycle (A -> B -> A or B -> A -> B)

    Returns:
        L1 loss between original and reconstructed
    """
    return F.l1_loss(real, reconstructed)


def identity_loss(real: torch.Tensor, same: torch.Tensor) -> torch.Tensor:
    """
    Calculate identity loss (L1).

    Encourages the generator to preserve the input when given an image
    from the target domain: G_B(B) ≈ B and G_A(A) ≈ A

    This helps preserve color and tonal characteristics.

    Args:
        real: Input image from target domain
        same: Generator output when given image from its target domain

    Returns:
        L1 loss between input and output
    """
    return F.l1_loss(real, same)


class CycleGANLoss:
    """
    Combined loss manager for CycleGAN.

    Handles computation of all losses:
    - Generator adversarial loss (for both G_A and G_B)
    - Discriminator adversarial loss (for both D_A and D_B)
    - Cycle consistency loss
    - Identity loss (optional)

    Args:
        lambda_cycle: Weight for cycle consistency loss
        lambda_identity: Weight for identity loss (as fraction of lambda_cycle)
        use_identity: Whether to use identity loss
        device: Device to place loss functions on
    """

    def __init__(
        self,
        lambda_cycle: float = 10.0,
        lambda_identity: float = 0.5,
        use_identity: bool = True,
        device: str = 'cuda'
    ):
        self.lambda_cycle = lambda_cycle
        self.lambda_identity = lambda_identity * lambda_cycle if use_identity else 0
        self.use_identity = use_identity

        self.gan_loss = GANLoss().to(device)

    def compute_generator_loss(
        self,
        real_A: torch.Tensor,
        real_B: torch.Tensor,
        fake_A: torch.Tensor,
        fake_B: torch.Tensor,
        rec_A: torch.Tensor,
        rec_B: torch.Tensor,
        D_A_fake: torch.Tensor,
        D_B_fake: torch.Tensor,
        idt_A: torch.Tensor = None,
        idt_B: torch.Tensor = None
    ) -> dict:
        """
        Compute all generator losses.

        Args:
            real_A: Real images from domain A
            real_B: Real images from domain B
            fake_A: Generated images (B -> A)
            fake_B: Generated images (A -> B)
            rec_A: Reconstructed A (A -> B -> A)
            rec_B: Reconstructed B (B -> A -> B)
            D_A_fake: Discriminator A output on fake_A
            D_B_fake: Discriminator B output on fake_B
            idt_A: Identity output (A through G_B2A)
            idt_B: Identity output (B through G_A2B)

        Returns:
            Dictionary with individual losses and total
        """
        losses = {}

        # Adversarial losses (generators should fool discriminators)
        losses['G_A2B'] = self.gan_loss(D_B_fake, is_real=True)
        losses['G_B2A'] = self.gan_loss(D_A_fake, is_real=True)

        # Cycle consistency losses
        losses['cycle_A'] = cycle_consistency_loss(real_A, rec_A) * self.lambda_cycle
        losses['cycle_B'] = cycle_consistency_loss(real_B, rec_B) * self.lambda_cycle

        # Identity losses (optional)
        if self.use_identity and idt_A is not None and idt_B is not None:
            losses['idt_A'] = identity_loss(real_A, idt_A) * self.lambda_identity
            losses['idt_B'] = identity_loss(real_B, idt_B) * self.lambda_identity
        else:
            losses['idt_A'] = torch.tensor(0.0, device=real_A.device)
            losses['idt_B'] = torch.tensor(0.0, device=real_A.device)

        # Total generator loss
        losses['G_total'] = (
            losses['G_A2B'] + losses['G_B2A'] +
            losses['cycle_A'] + losses['cycle_B'] +
            losses['idt_A'] + losses['idt_B']
        )

        return losses

    def compute_discriminator_loss(
        self,
        D_real: torch.Tensor,
        D_fake: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute discriminator loss.

        Args:
            D_real: Discriminator output on real images
            D_fake: Discriminator output on fake images (from buffer)

        Returns:
            Total discriminator loss
        """
        loss_real = self.gan_loss(D_real, is_real=True)
        loss_fake = self.gan_loss(D_fake, is_real=False)
        return (loss_real + loss_fake) * 0.5


if __name__ == '__main__':
    # Test losses
    device = 'cpu'

    # Create dummy tensors
    real = torch.randn(1, 3, 256, 256)
    fake = torch.randn(1, 3, 256, 256)
    rec = torch.randn(1, 3, 256, 256)
    d_out = torch.randn(1, 1, 30, 30)

    # Test GAN loss
    gan_loss = GANLoss()
    loss_real = gan_loss(d_out, is_real=True)
    loss_fake = gan_loss(d_out, is_real=False)
    print(f"GAN loss (real): {loss_real.item():.4f}")
    print(f"GAN loss (fake): {loss_fake.item():.4f}")

    # Test cycle consistency loss
    cyc_loss = cycle_consistency_loss(real, rec)
    print(f"Cycle loss: {cyc_loss.item():.4f}")

    # Test identity loss
    idt_loss = identity_loss(real, fake)
    print(f"Identity loss: {idt_loss.item():.4f}")

    print("\nAll loss functions working correctly!")
