# vit_cifar10_classifier/dataset.py
"""
Dataset loading and preprocessing for ViT training
"""
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from typing import Tuple

class CIFAR10DataModule:
    """
    Handles CIFAR-10 data loading with ViT-appropriate preprocessing
    ViT expects 224x224 images (unlike ResNet which works with 32x32)
    """
    
    def __init__(
        self,
        data_dir: str = './data',
        batch_size: int = 128,
        num_workers: int = 4,
        image_size: int = 224
    ):
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.image_size = image_size
        
        # CIFAR-10 statistics (for normalization)
        self.mean = (0.4914, 0.4822, 0.4465)
        self.std = (0.2470, 0.2435, 0.2616)
    
    def get_transforms(self) -> Tuple[transforms.Compose, transforms.Compose]:
        """
        Get train and validation transforms
        ViT benefits from strong augmentation
        """
        train_transform = transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.RandomCrop(self.image_size, padding=28),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.1
            ),
            transforms.ToTensor(),
            transforms.Normalize(self.mean, self.std),
            transforms.RandomErasing(p=0.1)  # CutOut augmentation
        ])
        
        val_transform = transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.ToTensor(),
            transforms.Normalize(self.mean, self.std)
        ])
        
        return train_transform, val_transform
    
    def get_dataloaders(self) -> Tuple[DataLoader, DataLoader]:
        """
        Create train and validation dataloaders
        """
        train_transform, val_transform = self.get_transforms()
        
        # Load datasets
        train_dataset = datasets.CIFAR10(
            root=self.data_dir,
            train=True,
            download=True,
            transform=train_transform
        )
        
        val_dataset = datasets.CIFAR10(
            root=self.data_dir,
            train=False,
            download=True,
            transform=val_transform
        )
        
        # Create dataloaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=True if self.num_workers > 0 else False
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=True if self.num_workers > 0 else False
        )
        
        return train_loader, val_loader
    
    @staticmethod
    def get_class_names() -> list:
        """CIFAR-10 class names"""
        return [
            'airplane', 'automobile', 'bird', 'cat', 'deer',
            'dog', 'frog', 'horse', 'ship', 'truck'
        ]


# Example usage
if __name__ == '__main__':
    # Test dataset loading
    data_module = CIFAR10DataModule(
        batch_size=64,
        image_size=224
    )
    
    train_loader, val_loader = data_module.get_dataloaders()
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    print(f"Classes: {data_module.get_class_names()}")
    
    # Check a batch
    images, labels = next(iter(train_loader))
    print(f"Batch shape: {images.shape}")
    print(f"Labels shape: {labels.shape}")
    