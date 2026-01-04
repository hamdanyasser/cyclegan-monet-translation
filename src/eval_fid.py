"""
FID (Frechet Inception Distance) Evaluation Script.

Computes FID score between real and generated images to evaluate
the quality of CycleGAN translations.

Usage:
    python src/eval_fid.py --real_dir data/monet_jpg \
        --fake_dir outputs/baseline/generated_monet

Requirements:
    - torchmetrics (primary)
    - scipy (for matrix operations)
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Optional

import torch
import numpy as np
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import set_seed


def get_eval_args():
    """Parse evaluation arguments."""
    parser = argparse.ArgumentParser(
        description='Compute FID score between real and generated images',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        '--real_dir',
        type=str,
        required=True,
        help='Directory containing real images'
    )
    parser.add_argument(
        '--fake_dir',
        type=str,
        required=True,
        help='Directory containing generated/fake images'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=32,
        help='Batch size for feature extraction'
    )
    parser.add_argument(
        '--num_workers',
        type=int,
        default=4,
        help='Number of data loading workers'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda',
        help='Device to use (cuda or cpu)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed'
    )
    parser.add_argument(
        '--max_images',
        type=int,
        default=None,
        help='Maximum number of images to use (None for all)'
    )

    return parser.parse_args()


class ImageFolderDataset(Dataset):
    """Simple dataset for loading images from a directory."""

    def __init__(
        self,
        root: str,
        transform: transforms.Compose = None,
        max_images: Optional[int] = None
    ):
        self.root = Path(root)
        self.transform = transform

        # Get image files
        extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        self.files = []
        for ext in extensions:
            self.files.extend(self.root.glob(f'*{ext}'))
            self.files.extend(self.root.glob(f'*{ext.upper()}'))

        self.files = sorted(self.files)

        if max_images is not None:
            self.files = self.files[:max_images]

        if len(self.files) == 0:
            raise ValueError(f"No images found in {root}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = Image.open(self.files[idx]).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img


def get_fid_transform():
    """Get transform for FID computation (Inception expects 299x299)."""
    return transforms.Compose([
        transforms.Resize(299, transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(299),
        transforms.ToTensor(),
        # Inception normalization
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])


def compute_fid_torchmetrics(
    real_dir: str,
    fake_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    device: str = 'cuda',
    max_images: Optional[int] = None
) -> float:
    """
    Compute FID using torchmetrics.

    This is the recommended method as it handles all the complexity
    of Inception feature extraction and statistics computation.

    Args:
        real_dir: Directory containing real images
        fake_dir: Directory containing generated images
        batch_size: Batch size for processing
        num_workers: Number of data loading workers
        device: Device to use
        max_images: Maximum number of images to use

    Returns:
        FID score (lower is better)
    """
    try:
        from torchmetrics.image.fid import FrechetInceptionDistance
    except ImportError:
        raise ImportError(
            "torchmetrics not found. Install with: pip install torchmetrics\n"
            "Or use the fallback method with --fallback flag"
        )

    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Initialize FID metric
    fid = FrechetInceptionDistance(feature=2048, normalize=True).to(device)

    # Transform for FID (uses internal normalization if normalize=True)
    transform = transforms.Compose([
        transforms.Resize(299, transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(299),
        transforms.ToTensor(),
    ])

    # Create datasets
    real_dataset = ImageFolderDataset(real_dir, transform=transform, max_images=max_images)
    fake_dataset = ImageFolderDataset(fake_dir, transform=transform, max_images=max_images)

    print(f"Real images: {len(real_dataset)}")
    print(f"Fake images: {len(fake_dataset)}")

    # Create dataloaders
    real_loader = DataLoader(
        real_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    fake_loader = DataLoader(
        fake_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    # Update with real images
    print("Processing real images...")
    for batch in tqdm(real_loader, desc="Real"):
        batch = batch.to(device)
        fid.update(batch, real=True)

    # Update with fake images
    print("Processing fake images...")
    for batch in tqdm(fake_loader, desc="Fake"):
        batch = batch.to(device)
        fid.update(batch, real=False)

    # Compute FID
    print("Computing FID score...")
    fid_score = fid.compute().item()

    return fid_score


def compute_fid_manual(
    real_dir: str,
    fake_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    device: str = 'cuda',
    max_images: Optional[int] = None
) -> float:
    """
    Compute FID manually using InceptionV3 features.

    This is a fallback method if torchmetrics is not available.
    Uses the same methodology as the original FID paper.

    LIMITATIONS:
    - May have slight numerical differences from torchmetrics
    - Slower due to manual computation
    - Requires scipy for matrix square root

    Args:
        real_dir: Directory containing real images
        fake_dir: Directory containing generated images
        batch_size: Batch size for processing
        num_workers: Number of data loading workers
        device: Device to use
        max_images: Maximum number of images to use

    Returns:
        FID score (lower is better)
    """
    try:
        from scipy import linalg
    except ImportError:
        raise ImportError("scipy required for manual FID. Install with: pip install scipy")

    import torch.nn as nn
    from torchvision.models import inception_v3, Inception_V3_Weights

    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print("NOTE: Using manual FID computation (fallback method)")

    # Load InceptionV3
    print("Loading InceptionV3...")
    inception = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1)
    inception.fc = nn.Identity()  # Remove final FC layer
    inception = inception.to(device)
    inception.eval()

    # Transform
    transform = get_fid_transform()

    # Create datasets
    real_dataset = ImageFolderDataset(real_dir, transform=transform, max_images=max_images)
    fake_dataset = ImageFolderDataset(fake_dir, transform=transform, max_images=max_images)

    print(f"Real images: {len(real_dataset)}")
    print(f"Fake images: {len(fake_dataset)}")

    def extract_features(dataset, desc):
        """Extract InceptionV3 features from dataset."""
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )

        features = []
        with torch.no_grad():
            for batch in tqdm(loader, desc=desc):
                batch = batch.to(device)
                feat = inception(batch)
                features.append(feat.cpu().numpy())

        return np.concatenate(features, axis=0)

    # Extract features
    real_features = extract_features(real_dataset, "Real features")
    fake_features = extract_features(fake_dataset, "Fake features")

    # Compute statistics
    mu_real = np.mean(real_features, axis=0)
    mu_fake = np.mean(fake_features, axis=0)
    sigma_real = np.cov(real_features, rowvar=False)
    sigma_fake = np.cov(fake_features, rowvar=False)

    # Compute FID
    print("Computing FID score...")
    diff = mu_real - mu_fake

    # Product of covariances
    covmean, _ = linalg.sqrtm(sigma_real @ sigma_fake, disp=False)

    # Handle numerical errors
    if not np.isfinite(covmean).all():
        print("WARNING: Singular matrix, adding epsilon")
        offset = np.eye(sigma_real.shape[0]) * 1e-6
        covmean = linalg.sqrtm((sigma_real + offset) @ (sigma_fake + offset))

    # Handle complex numbers
    if np.iscomplexobj(covmean):
        covmean = covmean.real

    # FID formula
    fid_score = diff @ diff + np.trace(sigma_real + sigma_fake - 2 * covmean)

    return float(fid_score)


def evaluate_cyclegan_fid(
    checkpoint_path: str,
    data_dir: str,
    output_dir: str,
    direction: str = 'A2B',
    batch_size: int = 32,
    device: str = 'cuda'
) -> dict:
    """
    Complete evaluation pipeline: generate images and compute FID.

    Args:
        checkpoint_path: Path to CycleGAN checkpoint
        data_dir: Path to original data directory
        output_dir: Path to save generated images
        direction: Translation direction
        batch_size: Batch size
        device: Device to use

    Returns:
        Dictionary with FID score and paths
    """
    from src.infer import infer
    import argparse

    # Determine source and target directories
    if direction == 'A2B':
        source_name = 'photo_jpg'
        target_name = 'monet_jpg'
    else:
        source_name = 'monet_jpg'
        target_name = 'photo_jpg'

    source_dir = os.path.join(data_dir, source_name)
    target_dir = os.path.join(data_dir, target_name)
    generated_dir = os.path.join(output_dir, f'generated_{target_name}')

    # Generate images
    print(f"\nGenerating {direction} translations...")
    infer_args = argparse.Namespace(
        checkpoint=checkpoint_path,
        input_dir=source_dir,
        output_dir=generated_dir,
        direction=direction,
        image_size=256,
        batch_size=batch_size,
        num_workers=4,
        ngf=64,
        n_residual=9,
        seed=42
    )
    infer(infer_args)

    # Compute FID
    print(f"\nComputing FID: {target_dir} vs {generated_dir}")
    fid_score = compute_fid_torchmetrics(
        real_dir=target_dir,
        fake_dir=generated_dir,
        batch_size=batch_size,
        device=device
    )

    return {
        'fid': fid_score,
        'direction': direction,
        'real_dir': target_dir,
        'fake_dir': generated_dir
    }


def main():
    """Main entry point."""
    args = get_eval_args()
    set_seed(args.seed)

    try:
        fid_score = compute_fid_torchmetrics(
            real_dir=args.real_dir,
            fake_dir=args.fake_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=args.device,
            max_images=args.max_images
        )
    except ImportError:
        print("torchmetrics not available, using manual computation...")
        fid_score = compute_fid_manual(
            real_dir=args.real_dir,
            fake_dir=args.fake_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=args.device,
            max_images=args.max_images
        )

    print("\n" + "=" * 50)
    print(f"FID Score: {fid_score:.2f}")
    print("=" * 50)
    print("\nInterpretation:")
    print("  - Lower is better (closer to real distribution)")
    print("  - FID < 50: Good quality")
    print("  - FID 50-100: Moderate quality")
    print("  - FID > 100: Lower quality")

    return fid_score


if __name__ == '__main__':
    main()
