"""
CycleGAN Inference Script.

Translates all images in a folder using a trained generator.

Usage:
    # Photo to Monet style
    python src/infer.py --checkpoint outputs/baseline/checkpoints/latest.pth \
        --input_dir data/photo_jpg --output_dir outputs/monet_generated \
        --direction A2B

    # Monet to Photo style
    python src/infer.py --checkpoint outputs/baseline/checkpoints/latest.pth \
        --input_dir data/monet_jpg --output_dir outputs/photo_generated \
        --direction B2A
"""

import argparse
import os
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm
from PIL import Image

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import ResNetGenerator
from src.data import InferenceDataset, get_inference_transform
from src.utils import denormalize, set_seed


def get_infer_args():
    """Parse inference arguments."""
    parser = argparse.ArgumentParser(
        description='CycleGAN Inference',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        '--checkpoint',
        type=str,
        required=True,
        help='Path to model checkpoint'
    )
    parser.add_argument(
        '--input_dir',
        type=str,
        required=True,
        help='Directory containing input images'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        required=True,
        help='Directory to save translated images'
    )
    parser.add_argument(
        '--direction',
        type=str,
        default='A2B',
        choices=['A2B', 'B2A'],
        help='Translation direction (A2B: Photo->Monet, B2A: Monet->Photo)'
    )
    parser.add_argument(
        '--image_size',
        type=int,
        default=256,
        help='Image size for inference'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=4,
        help='Batch size for inference'
    )
    parser.add_argument(
        '--num_workers',
        type=int,
        default=4,
        help='Number of data loading workers'
    )
    parser.add_argument(
        '--ngf',
        type=int,
        default=64,
        help='Number of generator filters (must match training)'
    )
    parser.add_argument(
        '--n_residual',
        type=int,
        default=9,
        help='Number of residual blocks (must match training)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed'
    )

    return parser.parse_args()


def infer(args):
    """
    Run inference on all images in input directory.

    Args:
        args: Inference arguments
    """
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Output directory: {args.output_dir}")

    # Load checkpoint
    print(f"Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)

    # Get model config from checkpoint if available
    if 'args' in checkpoint:
        ckpt_args = checkpoint['args']
        ngf = ckpt_args.get('ngf', args.ngf)
        n_residual = ckpt_args.get('n_residual', args.n_residual)
        print(f"Using model config from checkpoint: ngf={ngf}, n_residual={n_residual}")
    else:
        ngf = args.ngf
        n_residual = args.n_residual
        print(f"Using provided model config: ngf={ngf}, n_residual={n_residual}")

    # Create generator
    generator = ResNetGenerator(
        input_channels=3,
        output_channels=3,
        ngf=ngf,
        n_residual=n_residual
    ).to(device)

    # Load weights
    if args.direction == 'A2B':
        if 'G_A2B' in checkpoint:
            generator.load_state_dict(checkpoint['G_A2B'])
        else:
            # Try loading as direct state dict
            generator.load_state_dict(checkpoint)
        print("Loaded G_A2B (Photo -> Monet)")
    else:
        if 'G_B2A' in checkpoint:
            generator.load_state_dict(checkpoint['G_B2A'])
        else:
            generator.load_state_dict(checkpoint)
        print("Loaded G_B2A (Monet -> Photo)")

    generator.eval()

    # Create dataset and dataloader
    transform = get_inference_transform(args.image_size)
    dataset = InferenceDataset(args.input_dir, transform=transform)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )

    print(f"Found {len(dataset)} images to process")

    # Process images
    with torch.no_grad():
        for images, filenames in tqdm(dataloader, desc="Translating"):
            images = images.to(device)

            # Generate translations
            outputs = generator(images)

            # Denormalize from [-1, 1] to [0, 1]
            outputs = denormalize(outputs)
            outputs = torch.clamp(outputs, 0, 1)

            # Save each image
            for output, filename in zip(outputs, filenames):
                output_path = os.path.join(args.output_dir, filename)
                save_image(output, output_path)

    print(f"\nDone! Translated {len(dataset)} images")
    print(f"Output saved to: {args.output_dir}")


def translate_single_image(
    checkpoint_path: str,
    image_path: str,
    output_path: str,
    direction: str = 'A2B',
    image_size: int = 256,
    device: str = 'cuda'
) -> None:
    """
    Translate a single image.

    Args:
        checkpoint_path: Path to model checkpoint
        image_path: Path to input image
        output_path: Path to save translated image
        direction: Translation direction ('A2B' or 'B2A')
        image_size: Image size for processing
        device: Device to use
    """
    device = torch.device(device if torch.cuda.is_available() else 'cpu')

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Get model config
    if 'args' in checkpoint:
        ckpt_args = checkpoint['args']
        ngf = ckpt_args.get('ngf', 64)
        n_residual = ckpt_args.get('n_residual', 9)
    else:
        ngf, n_residual = 64, 9

    # Create and load generator
    generator = ResNetGenerator(
        input_channels=3,
        output_channels=3,
        ngf=ngf,
        n_residual=n_residual
    ).to(device)

    if direction == 'A2B':
        generator.load_state_dict(checkpoint.get('G_A2B', checkpoint))
    else:
        generator.load_state_dict(checkpoint.get('G_B2A', checkpoint))

    generator.eval()

    # Load and transform image
    transform = get_inference_transform(image_size)
    image = Image.open(image_path).convert('RGB')
    input_tensor = transform(image).unsqueeze(0).to(device)

    # Generate
    with torch.no_grad():
        output = generator(input_tensor)
        output = denormalize(output)
        output = torch.clamp(output, 0, 1)

    # Save
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    save_image(output.squeeze(0), output_path)
    print(f"Saved translated image to {output_path}")


def main():
    """Main entry point."""
    args = get_infer_args()
    infer(args)


if __name__ == '__main__':
    main()
