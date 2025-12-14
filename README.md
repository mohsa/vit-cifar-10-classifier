# Vision Transformer (ViT) - CIFAR-10 Classifier

Fine-tuned Vision Transformer (ViT-B/16) for CIFAR-10 image classification using transfer learning.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Train model
python train.py

# Evaluate results
python evaluate.py
```

## Results

| Model | Accuracy | Parameters |
|-------|----------|------------|
| ViT-B/16 | 94.4% | 86M |

## Project Structure

```
├── dataset.py      # Data loading & augmentation
├── model.py        # ViT model architecture
├── train.py        # Training script
├── evaluate.py     # Evaluation & visualization
└── requirements.txt
```

## Configuration

Edit `train.py` to customize:
- `batch_size`: 128 (default)
- `num_epochs`: 50 (default)
- `learning_rate`: 3e-4
- `freeze_backbone`: False (set True for faster training)

## Training Time

- **Quick test** (frozen backbone, 20 epochs): ~30 minutes
- **Full training** (50 epochs): ~2-3 hours on GPU

## Week 2 Project

Part of ML/AI relearning journey - implementing modern transformer architectures for computer vision.

**Author**: Saif  
**Date**: December 2025
