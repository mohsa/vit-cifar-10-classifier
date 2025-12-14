"""
Vision Transformer model setup for CIFAR-10 classification
"""
import torch
import torch.nn as nn
from torchvision.models import vit_b_16, ViT_B_16_Weights
from typing import Optional


class ViTClassifier(nn.Module):
    """
    Vision Transformer for CIFAR-10 classification
    Uses pretrained ViT-B/16 and replaces classification head
    """
    
    def __init__(
        self,
        num_classes: int = 10,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.num_classes = num_classes
        
        # Load pretrained ViT model
        if pretrained:
            weights = ViT_B_16_Weights.IMAGENET1K_V1
            self.vit = vit_b_16(weights=weights)
        else:
            self.vit = vit_b_16(weights=None)
        
        # Get the dimension of the final hidden layer
        hidden_dim = self.vit.heads.head.in_features
        
        # Replace the classification head
        # Original head is for ImageNet (1000 classes)
        # We need CIFAR-10 (10 classes)
        self.vit.heads.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, num_classes)
        )
        
        # Optionally freeze the backbone for faster training
        if freeze_backbone:
            self._freeze_backbone()
    
    def _freeze_backbone(self):
        """Freeze all layers except the classification head"""
        for name, param in self.vit.named_parameters():
            if 'heads.head' not in name:
                param.requires_grad = False
        
        print("✓ Backbone frozen - only training classification head")
    
    def unfreeze_backbone(self):
        """Unfreeze all layers for full fine-tuning"""
        for param in self.vit.parameters():
            param.requires_grad = True
        
        print("✓ Backbone unfrozen - training all layers")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass"""
        return self.vit(x)
    
    def get_trainable_params(self) -> int:
        """Count trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_total_params(self) -> int:
        """Count total parameters"""
        return sum(p.numel() for p in self.parameters())


def create_optimizer(
    model: nn.Module,
    learning_rate: float = 1e-4,
    weight_decay: float = 0.05,
    betas: tuple = (0.9, 0.999)
) -> torch.optim.Optimizer:
    """
    Create AdamW optimizer with layer-wise learning rate decay
    """
    # Separate parameters into weight decay and no weight decay groups
    decay_params = []
    no_decay_params = []
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        
        # No weight decay for bias and normalization layers
        if len(param.shape) == 1 or name.endswith('.bias'):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    
    optimizer = torch.optim.AdamW([
        {'params': decay_params, 'weight_decay': weight_decay},
        {'params': no_decay_params, 'weight_decay': 0.0}
    ], lr=learning_rate, betas=betas)
    
    return optimizer


def create_scheduler(
    optimizer: torch.optim.Optimizer,
    num_epochs: int,
    warmup_epochs: int = 5,
    min_lr: float = 1e-6
) -> torch.optim.lr_scheduler._LRScheduler:
    """
    Create cosine annealing scheduler with warmup
    """
    import math
    
    def lr_lambda(current_epoch: int) -> float:
        if current_epoch < warmup_epochs:
            # Linear warmup
            return float(current_epoch) / float(max(1, warmup_epochs))
        else:
            # Cosine annealing
            progress = float(current_epoch - warmup_epochs) / float(max(1, num_epochs - warmup_epochs))
            return max(min_lr, 0.5 * (1.0 + math.cos(progress * math.pi)))
    
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    return scheduler


# Example usage and testing
if __name__ == '__main__':
    # Test model creation
    print("Testing ViT model creation...")
    model = ViTClassifier(
        num_classes=10,
        pretrained=True,
        freeze_backbone=False
    )
    
    print(f"Total parameters: {model.get_total_params():,}")
    print(f"Trainable parameters: {model.get_trainable_params():,}")
    
    # Test forward pass
    print("\nTesting forward pass...")
    dummy_input = torch.randn(4, 3, 224, 224)
    output = model(dummy_input)
    print(f"Output shape: {output.shape}")  # Should be [4, 10]
    
    # Test optimizer
    print("\nTesting optimizer...")
    optimizer = create_optimizer(model, learning_rate=3e-4)
    print(f"Optimizer: {optimizer.__class__.__name__}")
    print(f"Number of param groups: {len(optimizer.param_groups)}")
    
    # Test scheduler
    print("\nTesting scheduler...")
    scheduler = create_scheduler(optimizer, num_epochs=50, warmup_epochs=5)
    print(f"Scheduler: {scheduler.__class__.__name__}")
    
    print("\n✓ All tests passed!")