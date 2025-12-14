# vit_cifar10_classifier/evaluate.py
"""
Evaluation and comparison script
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
from pathlib import Path
import json

from model import ViTClassifier
from dataset import CIFAR10DataModule


class ModelEvaluator:
    """Evaluate trained models and generate comparison metrics"""
    
    def __init__(self, device: str = 'cuda'):
        self.device = device
        self.class_names = CIFAR10DataModule.get_class_names()
    
    @torch.no_grad()
    def evaluate_model(
        self,
        model: nn.Module,
        test_loader: DataLoader
    ) -> dict:
        """Comprehensive model evaluation"""
        model.eval()
        
        all_predictions = []
        all_labels = []
        all_probs = []
        
        correct = 0
        total = 0
        
        for images, labels in test_loader:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
            
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        
        accuracy = 100. * correct / total
        
        # Generate classification report
        report = classification_report(
            all_labels,
            all_predictions,
            target_names=self.class_names,
            output_dict=True
        )
        
        # Confusion matrix
        cm = confusion_matrix(all_labels, all_predictions)
        
        return {
            'accuracy': accuracy,
            'predictions': np.array(all_predictions),
            'labels': np.array(all_labels),
            'probabilities': np.array(all_probs),
            'classification_report': report,
            'confusion_matrix': cm
        }
    
    def plot_confusion_matrix(
        self,
        cm: np.ndarray,
        save_path: str = 'confusion_matrix.png'
    ):
        """Plot confusion matrix"""
        plt.figure(figsize=(12, 10))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=self.class_names,
            yticklabels=self.class_names
        )
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Confusion matrix saved to {save_path}")
    
    def plot_per_class_accuracy(
        self,
        report: dict,
        save_path: str = 'per_class_accuracy.png'
    ):
        """Plot per-class accuracy"""
        classes = self.class_names
        accuracies = [report[cls]['precision'] * 100 for cls in classes]
        
        plt.figure(figsize=(12, 6))
        bars = plt.bar(classes, accuracies, color='steelblue')
        plt.xlabel('Class')
        plt.ylabel('Precision (%)')
        plt.title('Per-Class Precision')
        plt.xticks(rotation=45)
        plt.ylim([0, 105])
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            plt.text(
                bar.get_x() + bar.get_width()/2.,
                height,
                f'{height:.1f}%',
                ha='center',
                va='bottom'
            )
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Per-class accuracy plot saved to {save_path}")
    
    def compare_models(
        self,
        vit_results: dict,
        resnet_results: dict,
        save_dir: str = './results'
    ):
        """Compare ViT vs ResNet performance"""
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Comparison metrics
        comparison = {
            'ViT': {
                'accuracy': vit_results['accuracy'],
                'macro_f1': vit_results['classification_report']['macro avg']['f1-score'],
                'weighted_f1': vit_results['classification_report']['weighted avg']['f1-score']
            },
            'ResNet': {
                'accuracy': resnet_results['accuracy'],
                'macro_f1': resnet_results['classification_report']['macro avg']['f1-score'],
                'weighted_f1': resnet_results['classification_report']['weighted avg']['f1-score']
            }
        }
        
        # Plot comparison
        metrics = ['accuracy', 'macro_f1', 'weighted_f1']
        metric_names = ['Accuracy', 'Macro F1', 'Weighted F1']
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        for idx, (metric, name) in enumerate(zip(metrics, metric_names)):
            vit_val = comparison['ViT'][metric] * (100 if 'f1' in metric else 1)
            resnet_val = comparison['ResNet'][metric] * (100 if 'f1' in metric else 1)
            
            bars = axes[idx].bar(['ViT', 'ResNet'], [vit_val, resnet_val],
                                 color=['steelblue', 'coral'])
            axes[idx].set_ylabel('Score (%)')
            axes[idx].set_title(name)
            axes[idx].set_ylim([0, 105])
            
            # Add values on bars
            for bar in bars:
                height = bar.get_height()
                axes[idx].text(
                    bar.get_x() + bar.get_width()/2.,
                    height,
                    f'{height:.2f}%',
                    ha='center',
                    va='bottom'
                )
        
        plt.tight_layout()
        plt.savefig(save_dir / 'model_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Model comparison saved to {save_dir / 'model_comparison.png'}")
        
        # Save comparison as JSON
        with open(save_dir / 'comparison.json', 'w') as f:
            json.dump(comparison, f, indent=4)
        print(f"✓ Comparison metrics saved to {save_dir / 'comparison.json'}")


# Main evaluation script
def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Load test data
    data_module = CIFAR10DataModule(batch_size=128, image_size=224)
    _, test_loader = data_module.get_dataloaders()
    
    # Load ViT model
    vit_model = ViTClassifier(num_classes=10, pretrained=False)
    checkpoint = torch.load('./checkpoints/best_model.pth')
    vit_model.load_state_dict(checkpoint['model_state_dict'])
    vit_model = vit_model.to(device)
    
    # Evaluate
    evaluator = ModelEvaluator(device=device)
    print("Evaluating ViT model...")
    vit_results = evaluator.evaluate_model(vit_model, test_loader)
    
    print(f"\nViT Accuracy: {vit_results['accuracy']:.2f}%")
    
    # Generate plots
    evaluator.plot_confusion_matrix(
        vit_results['confusion_matrix'],
        'vit_confusion_matrix.png'
    )
    evaluator.plot_per_class_accuracy(
        vit_results['classification_report'],
        'vit_per_class_accuracy.png'
    )
    
    print("\nEvaluation complete!")


if __name__ == '__main__':
    main()
