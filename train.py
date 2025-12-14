# vit_cifar10_classifier/train.py
"""
Training script for Vision Transformer on CIFAR-10
"""
import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
import wandb
from pathlib import Path
from typing import Dict, Optional
import time

from model import ViTClassifier, create_optimizer, create_scheduler
from dataset import CIFAR10DataModule


class ViTTrainer:
    """
    Trainer for Vision Transformer with mixed precision and gradient accumulation
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader,
        val_loader,
        optimizer,
        scheduler,
        device: str = 'cuda',
        num_epochs: int = 50,
        gradient_accumulation_steps: int = 1,
        use_amp: bool = True,
        checkpoint_dir: str = './checkpoints',
        use_wandb: bool = False
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.num_epochs = num_epochs
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.use_amp = use_amp
        self.checkpoint_dir = Path(checkpoint_dir)
        self.use_wandb = use_wandb
        
        # Create checkpoint directory
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        
        # Mixed precision training
        self.scaler = GradScaler() if use_amp else None
        
        # Best model tracking
        self.best_val_acc = 0.0
        self.best_epoch = 0
        
        # Training history
        self.history = {
            'train_loss': [], 'train_acc': [],
            'val_loss': [], 'val_acc': [],
            'learning_rate': []
        }
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch"""
        self.model.train()
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch+1}/{self.num_epochs}')
        
        self.optimizer.zero_grad()
        
        for batch_idx, (images, labels) in enumerate(pbar):
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # Mixed precision training
            with autocast(enabled=self.use_amp):
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                loss = loss / self.gradient_accumulation_steps
            
            # Backward pass
            if self.use_amp:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
            
            # Gradient accumulation
            if (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                if self.use_amp:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                
                self.optimizer.zero_grad()
            
            # Calculate metrics
            total_loss += loss.item() * self.gradient_accumulation_steps
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': total_loss / (batch_idx + 1),
                'acc': 100. * correct / total
            })
        
        avg_loss = total_loss / len(self.train_loader)
        accuracy = 100. * correct / total
        
        return {'loss': avg_loss, 'accuracy': accuracy}
    
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Validate the model"""
        self.model.eval()
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.val_loader, desc='Validation')
        
        for images, labels in pbar:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({
                'loss': total_loss / (pbar.n + 1),
                'acc': 100. * correct / total
            })
        
        avg_loss = total_loss / len(self.val_loader)
        accuracy = 100. * correct / total
        
        return {'loss': avg_loss, 'accuracy': accuracy}
    
    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_acc': self.best_val_acc,
            'history': self.history
        }
        
        # Save latest checkpoint
        checkpoint_path = self.checkpoint_dir / 'latest_checkpoint.pth'
        torch.save(checkpoint, checkpoint_path)
        
        # Save best checkpoint
        if is_best:
            best_path = self.checkpoint_dir / 'best_model.pth'
            torch.save(checkpoint, best_path)
            print(f'✓ Best model saved with accuracy: {self.best_val_acc:.2f}%')
    
    def train(self):
        """Full training loop"""
        print(f"\n{'='*60}")
        print(f"Starting training for {self.num_epochs} epochs")
        print(f"Device: {self.device}")
        print(f"Mixed Precision: {self.use_amp}")
        print(f"Gradient Accumulation Steps: {self.gradient_accumulation_steps}")
        print(f"{'='*60}\n")
        
        start_time = time.time()
        
        for epoch in range(self.num_epochs):
            # Train
            train_metrics = self.train_epoch(epoch)
            
            # Validate
            val_metrics = self.validate()
            
            # Update scheduler
            self.scheduler.step()
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Save history
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['train_acc'].append(train_metrics['accuracy'])
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_acc'].append(val_metrics['accuracy'])
            self.history['learning_rate'].append(current_lr)
            
            # Log to wandb
            if self.use_wandb:
                wandb.log({
                    'epoch': epoch + 1,
                    'train_loss': train_metrics['loss'],
                    'train_acc': train_metrics['accuracy'],
                    'val_loss': val_metrics['loss'],
                    'val_acc': val_metrics['accuracy'],
                    'learning_rate': current_lr
                })
            
            # Print summary
            print(f'\nEpoch {epoch+1}/{self.num_epochs}')
            print(f"Train Loss: {train_metrics['loss']:.4f} | Train Acc: {train_metrics['accuracy']:.2f}%")
            print(f"Val Loss: {val_metrics['loss']:.4f} | Val Acc: {val_metrics['accuracy']:.2f}%")
            print(f"Learning Rate: {current_lr:.6f}")
            
            # Save checkpoint
            is_best = val_metrics['accuracy'] > self.best_val_acc
            if is_best:
                self.best_val_acc = val_metrics['accuracy']
                self.best_epoch = epoch + 1
            
            self.save_checkpoint(epoch, is_best)
            print(f"Best Val Acc: {self.best_val_acc:.2f}% (Epoch {self.best_epoch})")
            print('-' * 60)
        
        total_time = time.time() - start_time
        print(f'\n{"="*60}')
        print(f'Training completed in {total_time/60:.2f} minutes')
        print(f'Best validation accuracy: {self.best_val_acc:.2f}% at epoch {self.best_epoch}')
        print(f'{"="*60}\n')


# Main training script
def main():
    # Configuration
    config = {
        'batch_size': 128,
        'image_size': 224,
        'num_epochs': 4, #50,
        'learning_rate': 3e-4,
        'weight_decay': 0.05,
        'warmup_epochs': 5,
        'gradient_accumulation_steps': 1,
        'use_amp': True,
        'freeze_backbone': True, #False,
        'use_wandb': False
    }
    
    # Initialize wandb (optional)
    if config['use_wandb']:
        wandb.init(project='vit-cifar10', config=config)
    
    # Setup device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load data
    print("Loading CIFAR-10 dataset...")
    data_module = CIFAR10DataModule(
        batch_size=config['batch_size'],
        image_size=config['image_size']
    )
    train_loader, val_loader = data_module.get_dataloaders()
    
    # Create model
    print("Creating ViT model...")
    model = ViTClassifier(
        num_classes=10,
        pretrained=True,
        freeze_backbone=config['freeze_backbone']
    )
    print(f"Total parameters: {model.get_total_params():,}")
    print(f"Trainable parameters: {model.get_trainable_params():,}")
    
    # Create optimizer and scheduler
    optimizer = create_optimizer(
        model,
        learning_rate=config['learning_rate'],
        weight_decay=config['weight_decay']
    )
    
    scheduler = create_scheduler(
        optimizer,
        num_epochs=config['num_epochs'],
        warmup_epochs=config['warmup_epochs']
    )
    
    # Create trainer
    trainer = ViTTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        num_epochs=config['num_epochs'],
        gradient_accumulation_steps=config['gradient_accumulation_steps'],
        use_amp=config['use_amp'],
        use_wandb=config['use_wandb']
    )
    
    # Train
    trainer.train()


if __name__ == '__main__':
    main()