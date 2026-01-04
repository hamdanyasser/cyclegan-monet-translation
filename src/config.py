"""
Configuration management for CycleGAN training.

Provides:
- Command-line argument parsing
- YAML/JSON config file save/load
- Default hyperparameters
"""

import argparse
import json
import os
from pathlib import Path
from typing import Optional

import yaml


def get_args(args_list: Optional[list] = None) -> argparse.Namespace:
    """
    Parse command-line arguments for CycleGAN training.

    Args:
        args_list: Optional list of arguments (for testing)

    Returns:
        Parsed arguments namespace
    """
    parser = argparse.ArgumentParser(
        description='CycleGAN: Unpaired Image-to-Image Translation',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # ===================
    # Path arguments
    # ===================
    parser.add_argument(
        '--data_dir',
        type=str,
        required=True,
        help='Path to dataset directory containing monet_jpg/ and photo_jpg/'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='outputs',
        help='Base directory for outputs'
    )
    parser.add_argument(
        '--run_name',
        type=str,
        default='cyclegan_run',
        help='Name for this training run'
    )

    # ===================
    # Model arguments
    # ===================
    parser.add_argument(
        '--image_size',
        type=int,
        default=256,
        choices=[128, 256],
        help='Input image size (128 or 256)'
    )
    parser.add_argument(
        '--ngf',
        type=int,
        default=64,
        help='Number of generator filters in first conv layer'
    )
    parser.add_argument(
        '--ndf',
        type=int,
        default=64,
        help='Number of discriminator filters in first conv layer'
    )
    parser.add_argument(
        '--n_residual',
        type=int,
        default=None,
        help='Number of residual blocks (default: 6 for 128px, 9 for 256px)'
    )

    # ===================
    # Training arguments
    # ===================
    parser.add_argument(
        '--epochs',
        type=int,
        default=200,
        help='Number of training epochs'
    )
    parser.add_argument(
        '--start_epoch',
        type=int,
        default=0,
        help='Starting epoch (for resuming)'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=1,
        help='Batch size for training'
    )
    parser.add_argument(
        '--lr',
        type=float,
        default=0.0002,
        help='Initial learning rate for Adam optimizer'
    )
    parser.add_argument(
        '--beta1',
        type=float,
        default=0.5,
        help='Beta1 for Adam optimizer'
    )
    parser.add_argument(
        '--beta2',
        type=float,
        default=0.999,
        help='Beta2 for Adam optimizer'
    )
    parser.add_argument(
        '--lr_decay_start',
        type=int,
        default=100,
        help='Epoch to start linear learning rate decay'
    )

    # ===================
    # Loss arguments
    # ===================
    parser.add_argument(
        '--lambda_cycle',
        type=float,
        default=10.0,
        help='Weight for cycle consistency loss'
    )
    parser.add_argument(
        '--lambda_identity',
        type=float,
        default=0.5,
        help='Weight multiplier for identity loss (applied as lambda_identity * lambda_cycle)'
    )
    parser.add_argument(
        '--use_identity',
        action='store_true',
        default=True,
        help='Use identity loss'
    )
    parser.add_argument(
        '--no_identity',
        action='store_true',
        help='Disable identity loss'
    )

    # ===================
    # Misc arguments
    # ===================
    parser.add_argument(
        '--amp',
        action='store_true',
        help='Use automatic mixed precision training'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility'
    )
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Path to checkpoint to resume from'
    )
    parser.add_argument(
        '--save_freq',
        type=int,
        default=10,
        help='Save checkpoint every N epochs'
    )
    parser.add_argument(
        '--sample_freq',
        type=int,
        default=5,
        help='Save sample images every N epochs'
    )
    parser.add_argument(
        '--num_workers',
        type=int,
        default=4,
        help='Number of data loading workers'
    )
    parser.add_argument(
        '--buffer_size',
        type=int,
        default=50,
        help='Size of image replay buffer'
    )
    parser.add_argument(
        '--val_split',
        type=float,
        default=0.1,
        help='Fraction of data to use for validation'
    )

    # Parse arguments
    args = parser.parse_args(args_list)

    # Post-processing
    if args.no_identity:
        args.use_identity = False

    # Auto-set number of residual blocks based on image size
    if args.n_residual is None:
        args.n_residual = 9 if args.image_size == 256 else 6

    return args


def save_config(args: argparse.Namespace, path: str) -> None:
    """
    Save configuration to YAML file.

    Args:
        args: Argument namespace to save
        path: Output file path (.yaml or .json)
    """
    config_dict = vars(args).copy()

    # Convert Path objects to strings
    for k, v in config_dict.items():
        if isinstance(v, Path):
            config_dict[k] = str(v)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.suffix in ['.yaml', '.yml']:
        with open(path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)
    elif path.suffix == '.json':
        with open(path, 'w') as f:
            json.dump(config_dict, f, indent=2)
    else:
        # Default to YAML
        with open(str(path) + '.yaml', 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)


def load_config(path: str) -> argparse.Namespace:
    """
    Load configuration from YAML or JSON file.

    Args:
        path: Path to config file

    Returns:
        Argument namespace with loaded configuration
    """
    path = Path(path)

    if path.suffix in ['.yaml', '.yml']:
        with open(path, 'r') as f:
            config_dict = yaml.safe_load(f)
    elif path.suffix == '.json':
        with open(path, 'r') as f:
            config_dict = json.load(f)
    else:
        raise ValueError(f"Unsupported config file format: {path.suffix}")

    return argparse.Namespace(**config_dict)


def print_config(args: argparse.Namespace) -> None:
    """Print configuration in a formatted way."""
    print("\n" + "=" * 50)
    print("Configuration")
    print("=" * 50)
    for k, v in sorted(vars(args).items()):
        print(f"  {k}: {v}")
    print("=" * 50 + "\n")


if __name__ == '__main__':
    # Test configuration
    args = get_args(['--data_dir', 'test_data'])
    print_config(args)
