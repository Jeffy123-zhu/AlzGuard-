"""
Visualization and interpretability tools for AlzGuard
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize

def plot_training_history(history):
    """Plot training and validation metrics"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Loss
    axes[0, 0].plot(history['train_loss'], label='Train Loss', linewidth=2)
    axes[0, 0].plot(history['val_loss'], label='Val Loss', linewidth=2)
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training and Validation Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Accuracy
    axes[0, 1].plot(history['train_acc'], label='Train Acc', linewidth=2)
    axes[0, 1].plot(history['val_acc'], label='Val Acc', linewidth=2)
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].set_title('Training and Validation Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # AUC
    axes[1, 0].plot(history['val_auc'], label='Val AUC', linewidth=2, color='green')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('AUC')
    axes[1, 0].set_title('Validation AUC Score')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # F1 Score
    axes[1, 1].plot(history['val_f1'], label='Val F1', linewidth=2, color='orange')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('F1 Score')
    axes[1, 1].set_title('Validation F1 Score')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_confusion_matrix(y_true, y_pred, class_names=None):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Count'})
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.title('Confusion Matrix - AlzGuard Predictions', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_roc_curves(y_true, y_probs, class_names, num_classes):
    """Plot ROC curves for multi-class classification"""
    y_true_bin = label_binarize(y_true, classes=range(num_classes))
    
    plt.figure(figsize=(10, 8))
    
    for i in range(num_classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_probs[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, linewidth=2, 
                label=f'{class_names[i] if class_names else f"Class {i}"} (AUC = {roc_auc:.3f})')
    
    plt.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Random Classifier')
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curves - Multi-Class Classification', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('roc_curves.png', dpi=300, bbox_inches='tight')
    plt.show()

def visualize_attention_weights(model, genetic_sample, mri_sample, device='cpu'):
    """Visualize cross-modal attention weights"""
    model.eval()
    with torch.no_grad():
        genetic_tensor = torch.FloatTensor(genetic_sample).unsqueeze(0).to(device)
        mri_tensor = torch.FloatTensor(mri_sample).unsqueeze(0).to(device)
        
        _, _, attention_weights = model(genetic_tensor, mri_tensor, return_attention=True)
        attention_weights = attention_weights.cpu().numpy()[0]
    
    plt.figure(figsize=(12, 6))
    sns.heatmap(attention_weights, cmap='YlOrRd', cbar_kws={'label': 'Attention Weight'})
    plt.xlabel('MRI Feature Index', fontsize=12)
    plt.ylabel('Genetic Feature Index', fontsize=12)
    plt.title('Cross-Modal Attention: Genetic ↔ MRI Interaction', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('attention_weights.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_feature_importance(model, feature_names_genetic, feature_names_mri, top_k=20):
    """Plot top important features from each modality"""
    # Extract weights from first layer of each encoder
    genetic_weights = model.genetic_encoder.encoder[0].weight.data.abs().mean(dim=0).cpu().numpy()
    mri_weights = model.mri_encoder.encoder[0].weight.data.abs().mean(dim=0).cpu().numpy()
    
    # Get top features
    top_genetic_idx = np.argsort(genetic_weights)[-top_k:]
    top_mri_idx = np.argsort(mri_weights)[-top_k:]
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Genetic features
    axes[0].barh(range(top_k), genetic_weights[top_genetic_idx], color='steelblue')
    axes[0].set_yticks(range(top_k))
    axes[0].set_yticklabels([f'SNP_{i}' for i in top_genetic_idx])
    axes[0].set_xlabel('Importance Score')
    axes[0].set_title(f'Top {top_k} Genetic Variants', fontweight='bold')
    axes[0].grid(axis='x', alpha=0.3)
    
    # MRI features
    axes[1].barh(range(top_k), mri_weights[top_mri_idx], color='coral')
    axes[1].set_yticks(range(top_k))
    axes[1].set_yticklabels([f'MRI_{i}' for i in top_mri_idx])
    axes[1].set_xlabel('Importance Score')
    axes[1].set_title(f'Top {top_k} MRI Features', fontweight='bold')
    axes[1].grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
    plt.show()

def generate_risk_report(model, genetic_data, mri_data, patient_id, device='cpu'):
    """Generate individual patient risk report"""
    model.eval()
    with torch.no_grad():
        genetic_tensor = torch.FloatTensor(genetic_data).unsqueeze(0).to(device)
        mri_tensor = torch.FloatTensor(mri_data).unsqueeze(0).to(device)
        
        class_logits, progression_score = model(genetic_tensor, mri_tensor)
        probs = torch.softmax(class_logits, dim=1).cpu().numpy()[0]
        predicted_class = np.argmax(probs)
        progression = progression_score.cpu().item()
    
    # Create report visualization
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Risk probabilities
    class_names = ['Normal', 'MCI', 'Moderate AD', 'Severe AD']
    colors = ['green', 'yellow', 'orange', 'red']
    axes[0].bar(class_names, probs, color=colors, alpha=0.7, edgecolor='black')
    axes[0].set_ylabel('Probability', fontsize=12)
    axes[0].set_title(f'Patient {patient_id} - Risk Assessment', fontsize=13, fontweight='bold')
    axes[0].set_ylim([0, 1])
    axes[0].grid(axis='y', alpha=0.3)
    
    # Progression indicator
    axes[1].barh(['Progression\nRisk'], [progression], color='crimson', alpha=0.7, edgecolor='black')
    axes[1].set_xlim([0, 1])
    axes[1].set_xlabel('Risk Score', fontsize=12)
    axes[1].set_title('Disease Progression Risk', fontsize=13, fontweight='bold')
    axes[1].grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'patient_{patient_id}_report.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"\n{'='*60}")
    print(f"ALZGUARD RISK REPORT - Patient ID: {patient_id}")
    print(f"{'='*60}")
    print(f"\nPredicted Diagnosis: {class_names[predicted_class]}")
    print(f"Confidence: {probs[predicted_class]*100:.1f}%")
    print(f"\nRisk Breakdown:")
    for i, (name, prob) in enumerate(zip(class_names, probs)):
        print(f"  {name:15s}: {prob*100:5.1f}%")
    print(f"\nProgression Risk Score: {progression:.3f}")
    print(f"{'='*60}\n")
