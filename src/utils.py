"""
Utility functions for CycleGAN training.

Includes:
- Seed setting for reproducibility
- Image replay buffer for discriminator training
- Image grid saving utilities
- Logging utilities
- Learning rate scheduler
"""

import os
import random
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision.utils import make_grid, save_image


def set_seed(seed: int = 42) -> None:
    """
    Set random seeds for reproducibility across all libraries.

    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # For full reproducibility (may impact performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)


class ReplayBuffer:
    """
    Replay buffer for storing previously generated images.

    Used to update discriminators using a history of generated images
    rather than only the most recent ones, which helps stabilize training.

    Args:
        max_size: Maximum number of images to store (default: 50)
    """

    def __init__(self, max_size: int = 50):
        self.max_size = max_size
        self.data = []

    def push_and_pop(self, images: torch.Tensor) -> torch.Tensor:
        """
        Add images to buffer and return images for discriminator update.

        With 50% probability, returns images from buffer instead of input.

        Args:
            images: Batch of generated images

        Returns:
            Images to use for discriminator update
        """
        result = []
        for image in images:
            image = image.unsqueeze(0)
            if len(self.data) < self.max_size:
                self.data.append(image)
                result.append(image)
            else:
                if random.random() > 0.5:
                    # Return random image from buffer
                    idx = random.randint(0, self.max_size - 1)
                    result.append(self.data[idx].clone())
                    self.data[idx] = image
                else:
                    result.append(image)
        return torch.cat(result, dim=0)


def denormalize(tensor: torch.Tensor) -> torch.Tensor:
    """
    Convert tensor from [-1, 1] to [0, 1] range for visualization.

    Args:
        tensor: Image tensor normalized to [-1, 1]

    Returns:
        Image tensor in [0, 1] range
    """
    return (tensor + 1) / 2


def save_image_grid(
    images: torch.Tensor,
    path: str,
    nrow: int = 4,
    normalize: bool = True
) -> None:
    """
    Save a batch of images as a grid.

    Args:
        images: Batch of images (B, C, H, W)
        path: Output file path
        nrow: Number of images per row
        normalize: Whether to denormalize from [-1, 1] to [0, 1]
    """
    if normalize:
        images = denormalize(images)
    images = torch.clamp(images, 0, 1)
    save_image(images, path, nrow=nrow, padding=2)


def save_sample_images(
    real_A: torch.Tensor,
    real_B: torch.Tensor,
    fake_A: torch.Tensor,
    fake_B: torch.Tensor,
    rec_A: torch.Tensor,
    rec_B: torch.Tensor,
    path: str,
    n_samples: int = 4
) -> None:
    """
    Save a grid showing translation results.

    Layout: Real A | Fake B | Rec A | Real B | Fake A | Rec B

    Args:
        real_A: Real images from domain A
        real_B: Real images from domain B
        fake_A: Generated images (B -> A)
        fake_B: Generated images (A -> B)
        rec_A: Reconstructed A (A -> B -> A)
        rec_B: Reconstructed B (B -> A -> B)
        path: Output file path
        n_samples: Number of samples to show
    """
    n = min(n_samples, real_A.size(0))

    # Concatenate horizontally for each sample
    rows = []
    for i in range(n):
        row = torch.cat([
            real_A[i:i+1],
            fake_B[i:i+1],
            rec_A[i:i+1],
            real_B[i:i+1],
            fake_A[i:i+1],
            rec_B[i:i+1]
        ], dim=0)
        rows.append(row)

    # Stack all rows
    grid = torch.cat(rows, dim=0)
    save_image_grid(grid, path, nrow=6)


class Logger:
    """
    Simple logger that writes to both file and console.

    Args:
        log_dir: Directory to save log file
        name: Logger name
    """

    def __init__(self, log_dir: str, name: str = "train"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Setup logging
        self.logger = logging.getLogger(name)
        self.logger.setLevel(logging.INFO)
        self.logger.handlers = []  # Clear existing handlers

        # File handler
        log_file = self.log_dir / "logs.txt"
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.INFO)

        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)

        # Formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)

        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)

        # Metrics storage
        self.metrics_history = {}

    def info(self, message: str) -> None:
        """Log info message."""
        self.logger.info(message)

    def log_metrics(self, epoch: int, metrics: dict) -> None:
        """
        Log training metrics.

        Args:
            epoch: Current epoch number
            metrics: Dictionary of metric names and values
        """
        msg = f"Epoch [{epoch}] "
        msg += " | ".join([f"{k}: {v:.4f}" for k, v in metrics.items()])
        self.logger.info(msg)

        # Store metrics history
        for k, v in metrics.items():
            if k not in self.metrics_history:
                self.metrics_history[k] = []
            self.metrics_history[k].append(v)

    def save_metrics(self, path: str) -> None:
        """Save metrics history to file."""
        import json
        with open(path, 'w') as f:
            json.dump(self.metrics_history, f, indent=2)


class LambdaLR:
    """
    Learning rate scheduler with linear decay.

    Keeps LR constant for first n_epochs, then linearly decays to 0.

    Args:
        n_epochs: Total number of epochs
        offset: Starting epoch (for resuming)
        decay_start_epoch: Epoch to start decay
    """

    def __init__(self, n_epochs: int, offset: int, decay_start_epoch: int):
        self.n_epochs = n_epochs
        self.offset = offset
        self.decay_start_epoch = decay_start_epoch

    def step(self, epoch: int) -> float:
        """Calculate learning rate multiplier for given epoch."""
        if epoch < self.decay_start_epoch:
            return 1.0
        return 1.0 - max(0, epoch + self.offset - self.decay_start_epoch) / (
            self.n_epochs - self.decay_start_epoch
        )


def get_lr_scheduler(optimizer, args, last_epoch: int = -1):
    """
    Create learning rate scheduler with linear decay.

    Args:
        optimizer: PyTorch optimizer
        args: Arguments containing n_epochs and lr_decay_start
        last_epoch: Last epoch for resuming

    Returns:
        torch.optim.lr_scheduler.LambdaLR
    """
    lr_lambda = LambdaLR(
        args.epochs,
        args.start_epoch if hasattr(args, 'start_epoch') else 0,
        args.lr_decay_start
    )
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lr_lambda.step,
        last_epoch=last_epoch
    )


def init_weights(net: nn.Module, init_type: str = 'normal', gain: float = 0.02) -> None:
    """
    Initialize network weights.

    Args:
        net: Network to initialize
        init_type: Initialization type ('normal', 'xavier', 'kaiming')
        gain: Scaling factor for weights
    """
    def init_func(m):
        classname = m.__class__.__name__
        if hasattr(m, 'weight') and (classname.find('Conv') != -1 or classname.find('Linear') != -1):
            if init_type == 'normal':
                nn.init.normal_(m.weight.data, 0.0, gain)
            elif init_type == 'xavier':
                nn.init.xavier_normal_(m.weight.data, gain=gain)
            elif init_type == 'kaiming':
                nn.init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
            else:
                raise NotImplementedError(f'Initialization {init_type} not implemented')

            if hasattr(m, 'bias') and m.bias is not None:
                nn.init.constant_(m.bias.data, 0.0)
        elif classname.find('BatchNorm2d') != -1:
            nn.init.normal_(m.weight.data, 1.0, gain)
            nn.init.constant_(m.bias.data, 0.0)
        elif classname.find('InstanceNorm2d') != -1:
            if m.weight is not None:
                nn.init.normal_(m.weight.data, 1.0, gain)
            if m.bias is not None:
                nn.init.constant_(m.bias.data, 0.0)

    net.apply(init_func)


def create_output_dirs(output_dir: str, run_name: str) -> dict:
    """
    Create output directory structure for a training run.

    Args:
        output_dir: Base output directory
        run_name: Name of the training run

    Returns:
        Dictionary with paths to subdirectories
    """
    run_dir = Path(output_dir) / run_name
    dirs = {
        'root': run_dir,
        'checkpoints': run_dir / 'checkpoints',
        'samples': run_dir / 'samples',
        'metrics': run_dir / 'metrics'
    }

    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    return {k: str(v) for k, v in dirs.items()}


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_model_summary(models: dict) -> None:
    """Print parameter counts for all models."""
    print("\n" + "=" * 50)
    print("Model Summary")
    print("=" * 50)
    total = 0
    for name, model in models.items():
        params = count_parameters(model)
        total += params
        print(f"{name}: {params:,} parameters")
    print("-" * 50)
    print(f"Total: {total:,} parameters")
    print("=" * 50 + "\n")
