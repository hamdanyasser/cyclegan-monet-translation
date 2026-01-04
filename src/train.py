"""
CycleGAN Training Script.

Trains generators and discriminators for unpaired image-to-image translation.

Usage:
    python src/train.py --data_dir /path/to/data --run_name baseline

For full options:
    python src/train.py --help
"""

import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import get_args, save_config, print_config
from src.data import get_dataloaders
from src.models import ResNetGenerator, PatchGANDiscriminator
from src.losses import CycleGANLoss
from src.utils import (
    set_seed,
    ReplayBuffer,
    Logger,
    get_lr_scheduler,
    init_weights,
    create_output_dirs,
    save_sample_images,
    print_model_summary
)


def train(args):
    """
    Main training function for CycleGAN.

    Args:
        args: Configuration namespace
    """
    # ==================
    # Setup
    # ==================
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create output directories
    dirs = create_output_dirs(args.output_dir, args.run_name)
    print(f"Output directory: {dirs['root']}")

    # Save configuration
    config_path = os.path.join(dirs['root'], 'config.yaml')
    save_config(args, config_path)
    print_config(args)

    # Initialize logger
    logger = Logger(dirs['root'])
    logger.info(f"Starting training run: {args.run_name}")

    # ==================
    # Data
    # ==================
    logger.info("Loading datasets...")
    train_loader, val_loader = get_dataloaders(args)
    logger.info(f"Training batches: {len(train_loader)}")
    logger.info(f"Validation batches: {len(val_loader)}")

    # ==================
    # Models
    # ==================
    logger.info("Initializing models...")

    # Generators
    G_A2B = ResNetGenerator(
        input_channels=3,
        output_channels=3,
        ngf=args.ngf,
        n_residual=args.n_residual
    ).to(device)

    G_B2A = ResNetGenerator(
        input_channels=3,
        output_channels=3,
        ngf=args.ngf,
        n_residual=args.n_residual
    ).to(device)

    # Discriminators
    D_A = PatchGANDiscriminator(
        input_channels=3,
        ndf=args.ndf
    ).to(device)

    D_B = PatchGANDiscriminator(
        input_channels=3,
        ndf=args.ndf
    ).to(device)

    # Initialize weights
    init_weights(G_A2B, init_type='normal', gain=0.02)
    init_weights(G_B2A, init_type='normal', gain=0.02)
    init_weights(D_A, init_type='normal', gain=0.02)
    init_weights(D_B, init_type='normal', gain=0.02)

    # Print model summary
    print_model_summary({
        'G_A2B': G_A2B,
        'G_B2A': G_B2A,
        'D_A': D_A,
        'D_B': D_B
    })

    # ==================
    # Optimizers
    # ==================
    optimizer_G = torch.optim.Adam(
        list(G_A2B.parameters()) + list(G_B2A.parameters()),
        lr=args.lr,
        betas=(args.beta1, args.beta2)
    )

    optimizer_D_A = torch.optim.Adam(
        D_A.parameters(),
        lr=args.lr,
        betas=(args.beta1, args.beta2)
    )

    optimizer_D_B = torch.optim.Adam(
        D_B.parameters(),
        lr=args.lr,
        betas=(args.beta1, args.beta2)
    )

    # Learning rate schedulers
    lr_scheduler_G = get_lr_scheduler(optimizer_G, args)
    lr_scheduler_D_A = get_lr_scheduler(optimizer_D_A, args)
    lr_scheduler_D_B = get_lr_scheduler(optimizer_D_B, args)

    # ==================
    # Loss and Buffers
    # ==================
    criterion = CycleGANLoss(
        lambda_cycle=args.lambda_cycle,
        lambda_identity=args.lambda_identity,
        use_identity=args.use_identity,
        device=device
    )

    buffer_A = ReplayBuffer(args.buffer_size)
    buffer_B = ReplayBuffer(args.buffer_size)

    # Mixed precision scaler
    scaler = GradScaler() if args.amp else None

    # ==================
    # Resume from checkpoint
    # ==================
    start_epoch = 0
    if args.resume:
        if os.path.isfile(args.resume):
            logger.info(f"Loading checkpoint: {args.resume}")
            checkpoint = torch.load(args.resume, map_location=device)

            start_epoch = checkpoint['epoch'] + 1
            G_A2B.load_state_dict(checkpoint['G_A2B'])
            G_B2A.load_state_dict(checkpoint['G_B2A'])
            D_A.load_state_dict(checkpoint['D_A'])
            D_B.load_state_dict(checkpoint['D_B'])
            optimizer_G.load_state_dict(checkpoint['optimizer_G'])
            optimizer_D_A.load_state_dict(checkpoint['optimizer_D_A'])
            optimizer_D_B.load_state_dict(checkpoint['optimizer_D_B'])

            logger.info(f"Resumed from epoch {start_epoch}")
        else:
            logger.info(f"No checkpoint found at {args.resume}, starting fresh")

    args.start_epoch = start_epoch

    # ==================
    # Training Loop
    # ==================
    logger.info("Starting training...")

    for epoch in range(start_epoch, args.epochs):
        G_A2B.train()
        G_B2A.train()
        D_A.train()
        D_B.train()

        # Epoch metrics
        epoch_metrics = {
            'G_total': 0, 'G_A2B': 0, 'G_B2A': 0,
            'cycle_A': 0, 'cycle_B': 0,
            'idt_A': 0, 'idt_B': 0,
            'D_A': 0, 'D_B': 0
        }

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")

        for batch_idx, batch in enumerate(pbar):
            real_A = batch['A'].to(device)
            real_B = batch['B'].to(device)

            # ==================
            # Train Generators
            # ==================
            optimizer_G.zero_grad()

            if args.amp:
                with autocast():
                    # Forward pass
                    fake_B = G_A2B(real_A)
                    fake_A = G_B2A(real_B)
                    rec_A = G_B2A(fake_B)
                    rec_B = G_A2B(fake_A)

                    # Identity (if enabled)
                    if args.use_identity:
                        idt_A = G_B2A(real_A)
                        idt_B = G_A2B(real_B)
                    else:
                        idt_A, idt_B = None, None

                    # Discriminator outputs for generator loss
                    D_A_fake = D_A(fake_A)
                    D_B_fake = D_B(fake_B)

                    # Generator losses
                    g_losses = criterion.compute_generator_loss(
                        real_A, real_B, fake_A, fake_B, rec_A, rec_B,
                        D_A_fake, D_B_fake, idt_A, idt_B
                    )

                scaler.scale(g_losses['G_total']).backward()
                scaler.step(optimizer_G)
            else:
                # Forward pass
                fake_B = G_A2B(real_A)
                fake_A = G_B2A(real_B)
                rec_A = G_B2A(fake_B)
                rec_B = G_A2B(fake_A)

                # Identity (if enabled)
                if args.use_identity:
                    idt_A = G_B2A(real_A)
                    idt_B = G_A2B(real_B)
                else:
                    idt_A, idt_B = None, None

                # Discriminator outputs for generator loss
                D_A_fake = D_A(fake_A)
                D_B_fake = D_B(fake_B)

                # Generator losses
                g_losses = criterion.compute_generator_loss(
                    real_A, real_B, fake_A, fake_B, rec_A, rec_B,
                    D_A_fake, D_B_fake, idt_A, idt_B
                )

                g_losses['G_total'].backward()
                optimizer_G.step()

            # ==================
            # Train Discriminator A
            # ==================
            optimizer_D_A.zero_grad()

            # Use replay buffer
            fake_A_buffer = buffer_A.push_and_pop(fake_A.detach())

            if args.amp:
                with autocast():
                    D_A_real = D_A(real_A)
                    D_A_fake = D_A(fake_A_buffer)
                    loss_D_A = criterion.compute_discriminator_loss(D_A_real, D_A_fake)

                scaler.scale(loss_D_A).backward()
                scaler.step(optimizer_D_A)
            else:
                D_A_real = D_A(real_A)
                D_A_fake = D_A(fake_A_buffer)
                loss_D_A = criterion.compute_discriminator_loss(D_A_real, D_A_fake)

                loss_D_A.backward()
                optimizer_D_A.step()

            # ==================
            # Train Discriminator B
            # ==================
            optimizer_D_B.zero_grad()

            # Use replay buffer
            fake_B_buffer = buffer_B.push_and_pop(fake_B.detach())

            if args.amp:
                with autocast():
                    D_B_real = D_B(real_B)
                    D_B_fake = D_B(fake_B_buffer)
                    loss_D_B = criterion.compute_discriminator_loss(D_B_real, D_B_fake)

                scaler.scale(loss_D_B).backward()
                scaler.step(optimizer_D_B)
                scaler.update()
            else:
                D_B_real = D_B(real_B)
                D_B_fake = D_B(fake_B_buffer)
                loss_D_B = criterion.compute_discriminator_loss(D_B_real, D_B_fake)

                loss_D_B.backward()
                optimizer_D_B.step()

            # ==================
            # Update metrics
            # ==================
            epoch_metrics['G_total'] += g_losses['G_total'].item()
            epoch_metrics['G_A2B'] += g_losses['G_A2B'].item()
            epoch_metrics['G_B2A'] += g_losses['G_B2A'].item()
            epoch_metrics['cycle_A'] += g_losses['cycle_A'].item()
            epoch_metrics['cycle_B'] += g_losses['cycle_B'].item()
            epoch_metrics['idt_A'] += g_losses['idt_A'].item()
            epoch_metrics['idt_B'] += g_losses['idt_B'].item()
            epoch_metrics['D_A'] += loss_D_A.item()
            epoch_metrics['D_B'] += loss_D_B.item()

            # Update progress bar
            pbar.set_postfix({
                'G': f"{g_losses['G_total'].item():.3f}",
                'D': f"{(loss_D_A.item() + loss_D_B.item())/2:.3f}"
            })

        # ==================
        # End of epoch
        # ==================
        # Average metrics
        n_batches = len(train_loader)
        for k in epoch_metrics:
            epoch_metrics[k] /= n_batches

        # Log metrics
        logger.log_metrics(epoch + 1, epoch_metrics)

        # Update learning rates
        lr_scheduler_G.step()
        lr_scheduler_D_A.step()
        lr_scheduler_D_B.step()

        current_lr = optimizer_G.param_groups[0]['lr']
        logger.info(f"Learning rate: {current_lr:.6f}")

        # ==================
        # Save samples
        # ==================
        if (epoch + 1) % args.sample_freq == 0:
            G_A2B.eval()
            G_B2A.eval()

            with torch.no_grad():
                # Get validation batch
                val_batch = next(iter(val_loader))
                val_A = val_batch['A'].to(device)
                val_B = val_batch['B'].to(device)

                # Generate translations
                fake_B = G_A2B(val_A)
                fake_A = G_B2A(val_B)
                rec_A = G_B2A(fake_B)
                rec_B = G_A2B(fake_A)

                # Save sample grid
                sample_path = os.path.join(
                    dirs['samples'],
                    f'epoch_{epoch+1:04d}.png'
                )
                save_sample_images(
                    val_A.cpu(), val_B.cpu(),
                    fake_A.cpu(), fake_B.cpu(),
                    rec_A.cpu(), rec_B.cpu(),
                    sample_path
                )
                logger.info(f"Saved samples to {sample_path}")

        # ==================
        # Save checkpoint
        # ==================
        if (epoch + 1) % args.save_freq == 0 or (epoch + 1) == args.epochs:
            checkpoint = {
                'epoch': epoch,
                'G_A2B': G_A2B.state_dict(),
                'G_B2A': G_B2A.state_dict(),
                'D_A': D_A.state_dict(),
                'D_B': D_B.state_dict(),
                'optimizer_G': optimizer_G.state_dict(),
                'optimizer_D_A': optimizer_D_A.state_dict(),
                'optimizer_D_B': optimizer_D_B.state_dict(),
                'args': vars(args)
            }

            # Save epoch checkpoint
            ckpt_path = os.path.join(
                dirs['checkpoints'],
                f'checkpoint_epoch_{epoch+1:04d}.pth'
            )
            torch.save(checkpoint, ckpt_path)

            # Save latest checkpoint
            latest_path = os.path.join(dirs['checkpoints'], 'latest.pth')
            torch.save(checkpoint, latest_path)

            logger.info(f"Saved checkpoint to {ckpt_path}")

    # ==================
    # Training complete
    # ==================
    logger.info("Training complete!")
    logger.save_metrics(os.path.join(dirs['metrics'], 'training_metrics.json'))

    # Save final models (just generators for inference)
    torch.save(G_A2B.state_dict(), os.path.join(dirs['checkpoints'], 'G_A2B_final.pth'))
    torch.save(G_B2A.state_dict(), os.path.join(dirs['checkpoints'], 'G_B2A_final.pth'))

    logger.info(f"Final models saved to {dirs['checkpoints']}")


def main():
    """Main entry point."""
    args = get_args()
    train(args)


if __name__ == '__main__':
    main()
