# Speech Emotion Recognition - Implementation Guide

## Setup Instructions

### 1. Environment Setup

```bash
# Create a virtual environment (recommended)
python -m venv ser_env
source ser_env/bin/activate  # On Windows: ser_env\Scripts\activate

# Install required packages
pip install librosa xgboost scikit-learn numpy pandas matplotlib seaborn
pip install soundfile audioread

# Verify installation
python -c "import librosa; print('Librosa version:', librosa.__version__)"
python -c "import xgboost; print('XGBoost version:', xgboost.__version__)"
```

### 2. Download Datasets

#### RAVDESS (English)
- URL: https://zenodo.org/records/1188976
- Download all 24 actor folders
- Extract to: `./datasets/RAVDESS/`
- Structure: `datasets/RAVDESS/Actor_01/...wav files`

#### SUBESCO (Bengali)
- URL: https://doi.org/10.5281/zenodo.4526477
- Download the complete dataset
- Extract to: `./datasets/SUBESCO/`
- Structure: `datasets/SUBESCO/...wav files`

### 3. Project Structure

Create the following folder structure:

```
SER_Project/
│
├── datasets/
│   ├── RAVDESS/
│   │   ├── Actor_01/
│   │   ├── Actor_02/
│   │   └── ...
│   └── SUBESCO/
│       └── audio_files/
│
├── src/
│   ├── 1_data_loader.py
│   ├── 2_feature_extraction.py
│   ├── 3_train_baseline.py
│   ├── 4_cross_lingual_transfer.py
│   └── 5_evaluate.py
│
├── models/
│   └── (saved models will go here)
│
├── features/
│   └── (extracted features will be saved here)
│
└── results/
    └── (evaluation results and plots)
```

### 4. Execution Order

Run the scripts in sequence:

```bash
# Step 1: Load and explore datasets
python src/1_data_loader.py

# Step 2: Extract features from audio files
python src/2_feature_extraction.py

# Step 3: Train baseline model on RAVDESS (English)
python src/3_train_baseline.py

# Step 4: Fine-tune on SUBESCO (Bengali) - Cross-lingual transfer
python src/4_cross_lingual_transfer.py

# Step 5: Evaluate and generate reports
python src/5_evaluate.py
```

### 5. Expected Outputs

After running all scripts, you should have:
- Extracted features saved as `.npy` files
- Trained models saved as `.pkl` files
- Performance metrics (accuracy, F1 scores)
- Confusion matrices and visualization plots
- Inference time benchmarks

### 6. Quick Test

To test a single audio file:

```python
from src.feature_extraction import extract_features
from xgboost import XGBClassifier
import pickle

# Load trained model
model = pickle.load(open('models/xgb_cross_lingual.pkl', 'rb'))

# Extract features from new audio
features = extract_features('path/to/test_audio.wav')

# Predict emotion
emotion = model.predict([features])[0]
emotion_map = {0: 'Neutral', 1: 'Happy', 2: 'Sad', 3: 'Angry'}
print(f"Predicted Emotion: {emotion_map[emotion]}")
```

### 7. Troubleshooting

**Issue: librosa fails to load audio**
```bash
pip install soundfile
# or
pip install audioread
```

**Issue: Out of memory during feature extraction**
- Process files in smaller batches
- Reduce n_mfcc parameter (try 20 instead of 40)

**Issue: Model training is slow**
- Reduce n_estimators in XGBoost (try 100 instead of 200)
- Use fewer audio samples for initial testing

### 8. Performance Expectations

Initial baseline (laptop CPU):
- Feature extraction: ~0.5-1 second per audio file
- Model training (RAVDESS): 2-5 minutes
- Fine-tuning (SUBESCO): 3-8 minutes
- Inference: <100ms per sample

Target metrics:
- Accuracy: >70%
- Macro F1: >0.65
- Model size: <10 MB

## Next Steps

After successful execution:
1. Experiment with different feature combinations
2. Try hyperparameter tuning
3. Test with real-time audio input
4. Prepare for model optimization (quantization)
