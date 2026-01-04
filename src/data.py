"""
Dataset and data loading utilities for CycleGAN.

Provides:
- UnpairedDataset for loading unpaired images from two domains
- Data augmentation transforms
- Train/validation split utilities
- DataLoader creation
"""

import os
import random
from pathlib import Path
from typing import Tuple, List, Optional, Dict

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image


class UnpairedDataset(Dataset):
    """
    Dataset for unpaired image-to-image translation.

    Loads images from two separate domains (A and B) without pairing.
    Each __getitem__ returns one random image from each domain.

    Expected directory structure:
        data_dir/
            monet_jpg/    (Domain A - paintings)
            photo_jpg/    (Domain B - photos)

    Args:
        root_A: Path to domain A images
        root_B: Path to domain B images
        transform: Transforms to apply to images
        unaligned: If True, random pairing; if False, aligned by index
    """

    def __init__(
        self,
        root_A: str,
        root_B: str,
        transform: transforms.Compose = None,
        unaligned: bool = True
    ):
        self.transform = transform
        self.unaligned = unaligned

        # Get image paths
        self.files_A = self._get_image_paths(root_A)
        self.files_B = self._get_image_paths(root_B)

        if len(self.files_A) == 0:
            raise ValueError(f"No images found in {root_A}")
        if len(self.files_B) == 0:
            raise ValueError(f"No images found in {root_B}")

    def _get_image_paths(self, root: str) -> List[str]:
        """Get all image file paths from directory."""
        root = Path(root)
        extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        paths = []

        for ext in extensions:
            paths.extend(root.glob(f'*{ext}'))
            paths.extend(root.glob(f'*{ext.upper()}'))

        return sorted([str(p) for p in paths])

    def __len__(self) -> int:
        """Return the maximum of the two domain sizes."""
        return max(len(self.files_A), len(self.files_B))

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        """
        Get a pair of images from domains A and B.

        Args:
            index: Item index

        Returns:
            Dictionary with 'A' and 'B' tensors
        """
        # Get image from domain A
        img_A = Image.open(self.files_A[index % len(self.files_A)]).convert('RGB')

        # Get image from domain B (random if unaligned)
        if self.unaligned:
            idx_B = random.randint(0, len(self.files_B) - 1)
        else:
            idx_B = index % len(self.files_B)
        img_B = Image.open(self.files_B[idx_B]).convert('RGB')

        # Apply transforms
        if self.transform:
            img_A = self.transform(img_A)
            img_B = self.transform(img_B)

        return {'A': img_A, 'B': img_B}


def get_transforms(image_size: int, is_train: bool = True) -> transforms.Compose:
    """
    Get image transforms for training or validation.

    Training transforms:
        - Resize to image_size + 30
        - Random crop to image_size
        - Random horizontal flip
        - Convert to tensor
        - Normalize to [-1, 1]

    Validation transforms:
        - Resize to image_size
        - Center crop to image_size
        - Convert to tensor
        - Normalize to [-1, 1]

    Args:
        image_size: Target image size
        is_train: Whether these are training transforms

    Returns:
        Composed transforms
    """
    if is_train:
        transform_list = [
            transforms.Resize(image_size + 30, transforms.InterpolationMode.BICUBIC),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ]
    else:
        transform_list = [
            transforms.Resize(image_size, transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ]

    return transforms.Compose(transform_list)


def split_files(
    files: List[str],
    val_ratio: float = 0.1,
    seed: int = 42
) -> Tuple[List[str], List[str]]:
    """
    Split file list into train and validation sets.

    Args:
        files: List of file paths
        val_ratio: Fraction for validation
        seed: Random seed for reproducibility

    Returns:
        Tuple of (train_files, val_files)
    """
    random.seed(seed)
    files = files.copy()
    random.shuffle(files)

    split_idx = int(len(files) * (1 - val_ratio))
    return files[:split_idx], files[split_idx:]


def get_domain_paths(data_dir: str) -> Tuple[str, str]:
    """
    Get paths to domain A (Monet) and domain B (Photo) directories.

    Supports common directory structures:
        - monet_jpg/ and photo_jpg/ (Kaggle competition)
        - trainA/ and trainB/ (original CycleGAN)
        - domainA/ and domainB/

    Args:
        data_dir: Root data directory

    Returns:
        Tuple of (domain_A_path, domain_B_path)

    Raises:
        ValueError: If expected directories not found
    """
    data_dir = Path(data_dir)

    # Try different naming conventions
    conventions = [
        ('monet_jpg', 'photo_jpg'),  # Kaggle
        ('trainA', 'trainB'),         # Original CycleGAN
        ('domainA', 'domainB'),       # Generic
        ('Monet', 'Photo'),           # Alternative
    ]

    for dir_A, dir_B in conventions:
        path_A = data_dir / dir_A
        path_B = data_dir / dir_B
        if path_A.exists() and path_B.exists():
            return str(path_A), str(path_B)

    # List existing directories for helpful error message
    existing = [d.name for d in data_dir.iterdir() if d.is_dir()]
    raise ValueError(
        f"Could not find domain directories in {data_dir}.\n"
        f"Expected one of: {conventions}\n"
        f"Found directories: {existing}\n"
        f"Please ensure your data is organized as:\n"
        f"  {data_dir}/monet_jpg/ (Monet paintings)\n"
        f"  {data_dir}/photo_jpg/ (Real photos)"
    )


def get_dataloaders(args) -> Tuple[DataLoader, DataLoader]:
    """
    Create training and validation data loaders.

    Args:
        args: Configuration namespace with data_dir, image_size, batch_size, etc.

    Returns:
        Tuple of (train_loader, val_loader)
    """
    # Get domain paths
    path_A, path_B = get_domain_paths(args.data_dir)

    # Get transforms
    train_transform = get_transforms(args.image_size, is_train=True)
    val_transform = get_transforms(args.image_size, is_train=False)

    # Create training dataset (full dataset, random pairing)
    train_dataset = UnpairedDataset(
        root_A=path_A,
        root_B=path_B,
        transform=train_transform,
        unaligned=True
    )

    # Create validation dataset (smaller, for sanity checks)
    # Note: For GANs, validation is mainly for visual inspection
    val_dataset = UnpairedDataset(
        root_A=path_A,
        root_B=path_B,
        transform=val_transform,
        unaligned=False  # Aligned for consistent validation samples
    )

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )

    return train_loader, val_loader


def get_inference_transform(image_size: int) -> transforms.Compose:
    """
    Get transforms for inference (no augmentation).

    Args:
        image_size: Target image size

    Returns:
        Composed transforms
    """
    return transforms.Compose([
        transforms.Resize(image_size, transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])


class InferenceDataset(Dataset):
    """
    Dataset for inference on a folder of images.

    Args:
        root: Path to directory containing images
        transform: Transforms to apply
    """

    def __init__(self, root: str, transform: transforms.Compose = None):
        self.transform = transform
        self.root = Path(root)

        # Get all image files
        extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        self.files = []
        for ext in extensions:
            self.files.extend(self.root.glob(f'*{ext}'))
            self.files.extend(self.root.glob(f'*{ext.upper()}'))
        self.files = sorted(self.files)

        if len(self.files) == 0:
            raise ValueError(f"No images found in {root}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, str]:
        """
        Get an image and its filename.

        Returns:
            Tuple of (image_tensor, filename)
        """
        path = self.files[index]
        img = Image.open(path).convert('RGB')

        if self.transform:
            img = self.transform(img)

        return img, path.name


if __name__ == '__main__':
    # Test data loading
    print("Testing data module...")

    # Test transforms
    train_tf = get_transforms(256, is_train=True)
    val_tf = get_transforms(256, is_train=False)
    print("Transforms created successfully")

    # Test with dummy data structure
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create dummy directories
        os.makedirs(os.path.join(tmpdir, 'monet_jpg'))
        os.makedirs(os.path.join(tmpdir, 'photo_jpg'))

        # Create dummy images
        from PIL import Image
        for i in range(5):
            img = Image.new('RGB', (300, 300), color='red')
            img.save(os.path.join(tmpdir, 'monet_jpg', f'monet_{i}.jpg'))
            img = Image.new('RGB', (300, 300), color='blue')
            img.save(os.path.join(tmpdir, 'photo_jpg', f'photo_{i}.jpg'))

        # Test dataset
        dataset = UnpairedDataset(
            os.path.join(tmpdir, 'monet_jpg'),
            os.path.join(tmpdir, 'photo_jpg'),
            transform=train_tf
        )

        sample = dataset[0]
        print(f"Sample A shape: {sample['A'].shape}")
        print(f"Sample B shape: {sample['B'].shape}")
        print(f"Dataset length: {len(dataset)}")

    print("\nData module tests passed!")
