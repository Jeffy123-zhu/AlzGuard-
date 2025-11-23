"""
AlzGuard - Multi-Modal Alzheimer's Detection System
Combines genetic variants and MRI features for early AD prediction
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)

print("="*70)
print("  AlzGuard: Multi-Modal Alzheimer's Detection")
print("="*70)

# ========== MODEL ARCHITECTURE ==========
class CrossModalAttention(nn.Module):
    def __init__(self, genetic_dim, mri_dim, hidden_dim=128):
        super().__init__()
        self.query = nn.Linear(genetic_dim, hidden_dim)
        self.key = nn.Linear(mri_dim, hidden_dim)
        self.value = nn.Linear(mri_dim, hidden_dim)
        self.scale = hidden_dim ** 0.5
        
    def forward(self, genetic_features, mri_features):
        Q = self.query(genetic_features)
        K = self.key(mri_features)
        V = self.value(mri_features)
        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        attention_weights = F.softmax(attention_scores, dim=-1)
        attended_features = torch.matmul(attention_weights, V)
        return attended_features, attention_weights

class AlzGuardModel(nn.Module):
    def __init__(self, genetic_dim, mri_dim, num_classes=4):
        super().__init__()
        # Genetic encoder
        self.genetic_encoder = nn.Sequential(
            nn.Linear(genetic_dim, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.3)
        )
        # MRI encoder
        self.mri_encoder = nn.Sequential(
            nn.Linear(mri_dim, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.3)
        )
        # Cross-attention
        self.cross_attention = CrossModalAttention(64, 64, 128)
        # Fusion
        self.fusion = nn.Sequential(
            nn.Linear(64 + 128 + 64, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3)
        )
        # Outputs
        self.classifier = nn.Linear(128, num_classes)
        self.progression_head = nn.Linear(128, 1)
        
    def forward(self, genetic_input, mri_input):
        genetic_features = self.genetic_encoder(genetic_input)
        mri_features = self.mri_encoder(mri_input)
        attended_features, _ = self.cross_attention(genetic_features, mri_features)
        fused = torch.cat([genetic_features, attended_features, mri_features], dim=1)
        fused = self.fusion(fused)
        return self.classifier(fused), self.progression_head(fused)

class MultiModalDataset(Dataset):
    def __init__(self, genetic_data, mri_data, labels):
        self.genetic_data = torch.FloatTensor(genetic_data)
        self.mri_data = torch.FloatTensor(mri_data)
        self.labels = torch.LongTensor(labels)
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, idx):
        return {'genetic': self.genetic_data[idx], 'mri': self.mri_data[idx], 'label': self.labels[idx]}

# ========== LOAD DATA ==========
print("\n[1/5] Loading data...")
# Load preprocessed genetic variant data from NIAGADS ADVP database
genetic_data = np.load('ALZ_Variant Datset/preprocessed_alz_data.npz')
X_genetic_train = genetic_data['X_train']
X_genetic_test = genetic_data['X_test']
y_genetic_train = genetic_data['y_train']
y_genetic_test = genetic_data['y_test']

if len(y_genetic_train.shape) > 1:
    y_genetic_train = np.argmax(y_genetic_train, axis=1)
    y_genetic_test = np.argmax(y_genetic_test, axis=1)

mri_train = pd.read_parquet('MRI Dataset/train.parquet')
mri_test = pd.read_parquet('MRI Dataset/test.parquet')

# Extract labels from MRI dataset
label_col = None
for col in ['diagnosis', 'label', 'class', 'Group', 'Diagnosis']:
    if col in mri_train.columns:
        label_col = col
        break

if label_col:
    le = LabelEncoder()
    y_mri_train = le.fit_transform(mri_train[label_col])
    y_mri_test = le.transform(mri_test[label_col])
    class_names = le.classes_.tolist()
    num_classes = len(class_names)
else:
    class_names = ['Normal', 'MCI', 'Moderate AD', 'Severe AD']
    num_classes = 4

feature_cols = mri_train.select_dtypes(include=[np.number]).columns.tolist()
X_mri_train = mri_train[feature_cols].fillna(0).values
X_mri_test = mri_test[feature_cols].fillna(0).values

print(f"  Genetic features: {X_genetic_train.shape}")
print(f"  MRI features: {X_mri_train.shape}")
print(f"  Disease classes: {class_names}")

# ========== PREPROCESS ==========
print("\n[2/5] Preprocessing and aligning datasets...")
# Align sample sizes between modalities
min_train = min(len(X_genetic_train), len(X_mri_train))
min_test = min(len(X_genetic_test), len(X_mri_test))

X_genetic_train, X_mri_train, y_train = X_genetic_train[:min_train], X_mri_train[:min_train], y_genetic_train[:min_train]
X_genetic_test, X_mri_test, y_test = X_genetic_test[:min_test], X_mri_test[:min_test], y_genetic_test[:min_test]

# Standardize features using z-score normalization
scaler_genetic = StandardScaler()
scaler_mri = StandardScaler()
X_genetic_train = scaler_genetic.fit_transform(X_genetic_train)
X_genetic_test = scaler_genetic.transform(X_genetic_test)
X_mri_train = scaler_mri.fit_transform(X_mri_train)
X_mri_test = scaler_mri.transform(X_mri_test)

# Create train/validation split with stratification
indices = np.arange(len(X_genetic_train))
train_idx, val_idx = train_test_split(indices, test_size=0.2, random_state=42, stratify=y_train)

train_dataset = MultiModalDataset(X_genetic_train[train_idx], X_mri_train[train_idx], y_train[train_idx])
val_dataset = MultiModalDataset(X_genetic_train[val_idx], X_mri_train[val_idx], y_train[val_idx])
test_dataset = MultiModalDataset(X_genetic_test, X_mri_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32)
test_loader = DataLoader(test_dataset, batch_size=32)

print(f"  Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")

# ========== BUILD MODEL ==========
print("\n[3/5] Building model...")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = AlzGuardModel(X_genetic_train.shape[1], X_mri_train.shape[1], num_classes).to(device)
print(f"  Device: {device}")
print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

# ========== TRAIN ==========
print("\n[4/5] Training model (30 epochs)...")
# Use cross-entropy loss for multi-class classification
criterion = nn.CrossEntropyLoss()
# AdamW optimizer with weight decay for regularization
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)

history = {'train_acc': [], 'val_acc': []}
best_val_acc = 0

for epoch in range(30):
    # Training phase
    # Train
    model.train()
    train_preds, train_labels = [], []
    for batch in train_loader:
        genetic, mri, labels = batch['genetic'].to(device), batch['mri'].to(device), batch['label'].to(device)
        optimizer.zero_grad()
        logits, _ = model(genetic, mri)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        train_preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
        train_labels.extend(labels.cpu().numpy())
    train_acc = accuracy_score(train_labels, train_preds)
    
    # Validation phase
    model.eval()
    val_preds, val_labels = [], []
    with torch.no_grad():
        for batch in val_loader:
            genetic, mri, labels = batch['genetic'].to(device), batch['mri'].to(device), batch['label'].to(device)
            logits, _ = model(genetic, mri)
            val_preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
            val_labels.extend(labels.cpu().numpy())
    val_acc = accuracy_score(val_labels, val_preds)
    
    history['train_acc'].append(train_acc)
    history['val_acc'].append(val_acc)
    
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), 'best_model.pth')
    
    if (epoch + 1) % 10 == 0:
        print(f"  Epoch {epoch+1}/30 - Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}")

# ========== EVALUATE ==========
print("\n[5/5] Evaluating on test set...")
# Load best model weights
model.load_state_dict(torch.load('best_model.pth'))
model.eval()

test_preds, test_labels, test_probs = [], [], []
with torch.no_grad():
    for batch in test_loader:
        genetic, mri, labels = batch['genetic'].to(device), batch['mri'].to(device), batch['label'].to(device)
        logits, _ = model(genetic, mri)
        probs = torch.softmax(logits, dim=1)
        test_preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
        test_labels.extend(labels.cpu().numpy())
        test_probs.extend(probs.cpu().numpy())

test_acc = accuracy_score(test_labels, test_preds)
test_f1 = f1_score(test_labels, test_preds, average='macro')

print(f"\n{'='*70}")
print(f"  FINAL RESULTS")
print(f"{'='*70}")
print(f"  Test Accuracy: {test_acc:.4f}")
print(f"  Test F1 Score: {test_f1:.4f}")
print(f"{'='*70}\n")

# ========== VISUALIZE ==========
print("Generating visualizations...")

# Training curves
plt.figure(figsize=(10, 5))
plt.plot(history['train_acc'], label='Train Accuracy', linewidth=2)
plt.plot(history['val_acc'], label='Val Accuracy', linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('AlzGuard Training History')
plt.legend()
plt.grid(alpha=0.3)
plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
print("  ✓ training_history.png")

# Confusion matrix
cm = confusion_matrix(test_labels, test_preds)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
print("  ✓ confusion_matrix.png")

# Sample patient report
sample_idx = 0
probs = test_probs[sample_idx]
plt.figure(figsize=(10, 5))
colors = ['green', 'yellow', 'orange', 'red'][:num_classes]
plt.bar(class_names, probs, color=colors, alpha=0.7, edgecolor='black')
plt.ylabel('Probability')
plt.title(f'Patient Risk Assessment - Sample {sample_idx}')
plt.ylim([0, 1])
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('patient_report.png', dpi=300, bbox_inches='tight')
print("  ✓ patient_report.png")

print("\n" + "="*70)
print("  AlzGuard execution completed successfully!")
print("  Generated files: best_model.pth, *.png")
print("="*70 + "\n")
