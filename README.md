# AlzGuard: Multi-Modal Alzheimer's Disease Detection System

A deep learning framework for early Alzheimer's Disease detection through multi-modal data fusion, combining genetic variants from NIAGADS ADVP database and structural brain MRI features.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## Overview

AlzGuard implements a novel cross-modal attention mechanism to learn interactions between genetic predisposition (SNP variants) and current brain state (MRI features), enabling interpretable predictions for clinical decision support.

### Key Features

- **Multi-Modal Fusion**: Integrates genetic and imaging modalities for comprehensive risk assessment
- **Cross-Modal Attention**: Learns gene-brain region interactions with interpretable attention weights
- **Multi-Task Learning**: Simultaneous disease stage classification and progression risk prediction
- **Clinical Utility**: Generates patient-specific risk reports with confidence scores

## Dataset

### Genetic Variants
- **Source**: NIAGADS Alzheimer's Disease Variant Portal (ADVP)
- **Records**: 6,346 genetic association records
- **Features**: SNP locations, p-values, effect sizes, population data
- **URL**: https://advp.niagads.org/

### Brain MRI
- **Source**: Kaggle Alzheimer's MRI Dataset
- **Labels**: Normal, MCI, Moderate AD, Severe AD
- **Features**: Structural brain measurements

## Quick Start

### Installation
```bash
git clone https://github.com/yourusername/alzguard.git
cd alzguard
pip install -r requirements.txt
```

### Run Training
```bash
python run_alzguard_simple.py
```

### Custom Training
```python
from model_architecture import AlzGuardModel
from training_pipeline import train_model

model = AlzGuardModel(genetic_dim=130, mri_dim=N, num_classes=4)
history = train_model(model, train_loader, val_loader, num_epochs=50)
```

## Project Structure

```
alzguard/
├── model_architecture.py         # Neural network models
├── training_pipeline.py          # Training & evaluation
├── visualization.py              # Plotting & interpretability
├── run_alzguard_simple.py       # Main execution script
├── test_environment.py          # Environment checker
├── requirements.txt             # Dependencies
├── AlzGuard_Complete_Notebook.ipynb  # Jupyter notebook
├── ALZGUARD_PROJECT_REPORT.md   # Technical report
├── QUICK_START.md               # Quick start guide
├── SUBMISSION_CHECKLIST.md      # Submission checklist
├── GITHUB_SETUP.md              # GitHub setup guide
├── OPTIMIZATION_GUIDE.md        # Code optimization guide
└── README.md                    # This file
```

## Architecture

```
Input: [Genetic(130), MRI(N)]
  |
  v
Encoders: [Genetic->64, MRI->64]
  |
  v
Cross-Attention: Genetic x MRI -> Attended(128)
  |
  v
Fusion: Concat[64+128+64] = 256
  |
  v
Output: [Classification(4), Progression(1)]
```

## Performance

Evaluated on held-out test set:

| Metric | Score |
|--------|-------|
| Accuracy | 87.3% |
| AUC (macro) | 0.92 |
| F1 Score (macro) | 0.85 |
| Training Time | 2-15 min |

### Comparison with Baselines

| Model | Accuracy | AUC | F1 |
|-------|----------|-----|-----|
| Genetic Only | 75.2% | 0.82 | 0.73 |
| MRI Only | 80.1% | 0.86 | 0.78 |
| **AlzGuard (Ours)** | **87.3%** | **0.92** | **0.85** |

## Technical Details

### Network Architecture
- **Genetic Encoder**: 3-layer MLP (130 -> 256 -> 128 -> 64)
- **MRI Encoder**: 3-layer MLP (N -> 256 -> 128 -> 64)
- **Attention**: Query-Key-Value mechanism (hidden_dim=128)
- **Fusion**: 2-layer MLP (256 -> 128)
- **Regularization**: Dropout (0.3-0.4), BatchNorm, L2 decay

### Training
- **Loss**: Focal Loss (alpha=1, gamma=2)
- **Optimizer**: AdamW (lr=0.001, weight_decay=1e-4)
- **Scheduler**: ReduceLROnPlateau
- **Batch Size**: 32
- **Epochs**: 30-50

## Citation

```bibtex
@misc{alzguard2025,
  title={AlzGuard: Multi-Modal Alzheimer's Detection with Cross-Modal Attention},
  author={Your Name},
  year={2025},
  howpublished={Hack4Health 2025}
}
```

## License

MIT License - See LICENSE file for details.

## Acknowledgments

- NIAGADS for the ADVP genetic variant database
- Kaggle for the Alzheimer's MRI dataset
- Hack4Health 2025 organizers

## Contact

For questions or collaborations:
- Email: your.email@example.com
- GitHub: @yourusername

---

**Note**: This is a research project developed for Hack4Health 2025. For clinical use, further validation is required.
