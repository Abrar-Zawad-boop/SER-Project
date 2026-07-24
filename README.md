# Speech Emotion Recognition - Quick Start Guide

## 📋 Overview
This project implements Speech Emotion Recognition (SER) for English and Bengali using lightweight XGBoost models with cross-lingual transfer learning for edge deployment.

## 🎯 Objectives
- Classify 4 emotions: Neutral, Happy, Sad, Angry
- Cross-lingual transfer: English (RAVDESS) → Bengali (SUBESCO)
- Target: >70% accuracy, <500ms inference time
- Lightweight model suitable for edge devices

## 🚀 Quick Start

### 1. Setup Environment
```bash
# Create virtual environment
python -m venv ser_env
source ser_env/bin/activate  # Windows: ser_env\Scripts\activate

# Install dependencies
pip install librosa xgboost scikit-learn numpy pandas matplotlib seaborn tqdm
```

### 2. Download Datasets

**RAVDESS (English)**
- URL: https://zenodo.org/records/1188976
- Extract to: `./datasets/RAVDESS/`

**SUBESCO (Bengali)**
- URL: https://doi.org/10.5281/zenodo.4526477
- Extract to: `./datasets/SUBESCO/`

### 3. Run Pipeline

Execute scripts in order:

```bash
# Step 1: Load datasets
python 1_data_loader.py

# Step 2: Extract features (takes 5-10 minutes)
python 2_feature_extraction.py

# Step 3: Train baseline on English
python 3_train_baseline.py

# Step 4: Transfer to Bengali
python 4_cross_lingual_transfer.py

# Step 5: Comprehensive evaluation
python 5_evaluate.py
```

## 📁 Project Structure

```
SER_Project/
│
├── datasets/
│   ├── RAVDESS/          # English dataset
│   │   ├── Actor_01/
│   │   └── ...
│   └── SUBESCO/          # Bengali dataset
│
├── features/             # Extracted features (.npy files)
│   ├── ravdess_X.npy
│   ├── ravdess_y.npy
│   ├── subesco_X.npy
│   └── subesco_y.npy
│
├── models/               # Trained models
│   ├── xgb_baseline_ravdess.pkl
│   └── xgb_cross_lingual.pkl
│
├── results/              # Evaluation results
│   ├── confusion_matrix_*.png
│   ├── transfer_comparison.png
│   ├── baseline_report.txt
│   └── transfer_report.txt
│
└── src/                  # Source code
    ├── 1_data_loader.py
    ├── 2_feature_extraction.py
    ├── 3_train_baseline.py
    ├── 4_cross_lingual_transfer.py
    └── 5_evaluate.py
```

## 🎬 Expected Runtime

- Data loading: < 1 minute
- Feature extraction: 5-10 minutes (depends on dataset size)
- Baseline training: 2-5 minutes
- Fine-tuning: 3-8 minutes
- Evaluation: < 2 minutes

**Total: ~20-30 minutes**

## 📊 Expected Results

### Performance Targets
- ✓ Accuracy: >70%
- ✓ Macro F1: >0.65
- ✓ Inference: <500ms per sample
- ✓ Model size: <10 MB

### Transfer Learning Benefits
- Zero-shot (English only on Bengali): ~40-50% accuracy
- Fine-tuned (Transfer learning): ~70-80% accuracy
- From scratch (Bengali only): ~60-70% accuracy

**Transfer learning gain: +10-20% improvement**

## 🧪 Testing Real-Time Prediction

```python
from xgboost import XGBClassifier
import pickle
import librosa
import numpy as np

# Load model
with open('models/xgb_cross_lingual.pkl', 'rb') as f:
    model = pickle.load(f)

# Extract features from audio
def extract_features(file_path):
    audio, _ = librosa.load(file_path, sr=22050, duration=3.0)
    mfcc = librosa.feature.mfcc(y=audio, sr=22050, n_mfcc=40)
    delta = librosa.feature.delta(mfcc)
    energy = librosa.feature.rms(y=audio)
    features = np.hstack([
        np.mean(mfcc, axis=1),
        np.mean(delta, axis=1),
        np.mean(energy, axis=1)
    ])
    return features

# Predict
features = extract_features('path/to/audio.wav')
prediction = model.predict([features])[0]
emotions = ['Neutral', 'Happy', 'Sad', 'Angry']
print(f"Predicted emotion: {emotions[prediction]}")
```

## 📈 Visualizations Generated

1. **Confusion Matrices**
   - Baseline model (English)
   - Fine-tuned model (Bengali)

2. **Transfer Learning Comparison**
   - Zero-shot vs Fine-tuned vs From-scratch

3. **Feature Importance**
   - Top 20 most important features

4. **Inference Time Distribution**
   - Histogram and box plot of inference times

## 🔧 Troubleshooting

### Issue: librosa fails to load
```bash
pip install soundfile audioread
```

### Issue: Out of memory
- Reduce `n_mfcc` from 40 to 20
- Process fewer files initially

### Issue: Low accuracy
- Check dataset quality
- Increase training data
- Tune hyperparameters (n_estimators, max_depth)

## 📝 Two-Day Deliverables Checklist

- [x] Dataset download and validation
- [x] Feature extraction script with examples
- [x] Baseline XGBoost model (English)
- [x] Cross-lingual transfer (Bengali)
- [x] Performance metrics and visualizations
- [x] Comprehensive documentation

## 🚀 Next Steps

1. **Model Optimization**
   - Quantization for reduced size
   - TensorFlow Lite conversion
   - ONNX export for cross-platform

2. **Real-time Integration**
   - Microphone input capture
   - Streaming audio processing
   - Live emotion prediction

3. **Edge Deployment**
   - Raspberry Pi testing
   - NVIDIA Jetson deployment
   - Performance benchmarking on hardware

4. **Robustness Testing**
   - Background noise evaluation
   - Accent variation testing
   - Real-world scenario validation

## 📚 References

- RAVDESS Dataset: https://zenodo.org/records/1188976
- SUBESCO Dataset: https://doi.org/10.5281/zenodo.4526477
- XGBoost Documentation: https://xgboost.readthedocs.io/
- Librosa Documentation: https://librosa.org/doc/

## 💡 Tips for Success

1. **Start small**: Test with a subset of data first
2. **Monitor progress**: Use tqdm progress bars
3. **Save checkpoints**: Models are saved automatically
4. **Check results**: Review visualization plots
5. **Document findings**: Update reports as you go

## 🎓 Research Alignment

This prototype addresses:
- ✓ Lightweight Bengali-centric SER
- ✓ Cross-lingual adaptability
- ✓ Edge deployment efficiency
- ✓ Generalization robustness

## 📞 Support

For issues or questions:
1. Check SETUP_GUIDE.md for detailed instructions
2. Review error messages in console output
3. Verify dataset paths and file structures
4. Ensure all dependencies are installed

---

**Ready to start? Run `python 1_data_loader.py` to begin!**
