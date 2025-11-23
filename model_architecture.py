"""
AlzGuard: Multi-Modal Deep Learning Architecture
Combines genetic variants and MRI features with cross-modal attention
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class CrossModalAttention(nn.Module):
    """Cross-attention mechanism between genetic and imaging modalities"""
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

class GeneticEncoder(nn.Module):
    """Encoder for genetic variant features"""
    def __init__(self, input_dim, hidden_dims=[256, 128, 64]):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.3)
            ])
            prev_dim = hidden_dim
        self.encoder = nn.Sequential(*layers)
        self.output_dim = hidden_dims[-1]
        
    def forward(self, x):
        return self.encoder(x)

class MRIEncoder(nn.Module):
    """Encoder for MRI imaging features"""
    def __init__(self, input_dim, hidden_dims=[256, 128, 64]):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.3)
            ])
            prev_dim = hidden_dim
        self.encoder = nn.Sequential(*layers)
        self.output_dim = hidden_dims[-1]
        
    def forward(self, x):
        return self.encoder(x)

class AlzGuardModel(nn.Module):
    """
    Multi-modal Alzheimer's prediction model with interpretability
    """
    def __init__(self, genetic_dim, mri_dim, num_classes=4, hidden_dim=128):
        super().__init__()
        
        # Modality-specific encoders
        self.genetic_encoder = GeneticEncoder(genetic_dim)
        self.mri_encoder = MRIEncoder(mri_dim)
        
        # Cross-modal attention
        self.cross_attention = CrossModalAttention(
            self.genetic_encoder.output_dim,
            self.mri_encoder.output_dim,
            hidden_dim
        )
        
        # Fusion layer
        fusion_dim = self.genetic_encoder.output_dim + hidden_dim + self.mri_encoder.output_dim
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        # Classification head
        self.classifier = nn.Linear(128, num_classes)
        
        # Progression prediction head (optional multi-task)
        self.progression_head = nn.Linear(128, 1)
        
    def forward(self, genetic_input, mri_input, return_attention=False):
        # Encode each modality
        genetic_features = self.genetic_encoder(genetic_input)
        mri_features = self.mri_encoder(mri_input)
        
        # Cross-modal attention
        attended_features, attention_weights = self.cross_attention(
            genetic_features, mri_features
        )
        
        # Concatenate all features
        fused_features = torch.cat([
            genetic_features,
            attended_features,
            mri_features
        ], dim=1)
        
        # Fusion and prediction
        fused = self.fusion(fused_features)
        class_logits = self.classifier(fused)
        progression_score = self.progression_head(fused)
        
        if return_attention:
            return class_logits, progression_score, attention_weights
        return class_logits, progression_score

class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance"""
    def __init__(self, alpha=1, gamma=2):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()
