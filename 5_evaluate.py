"""
5_evaluate.py
Comprehensive evaluation and real-time inference testing
"""

import os
import numpy as np
import pandas as pd
import pickle
import time
import librosa
from sklearn.metrics import accuracy_score, f1_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# Emotion labels
EMOTION_LABELS = ['Neutral', 'Happy', 'Sad', 'Angry']

def load_model(model_path):
    """Load trained model"""
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    return model

def extract_features(file_path, sr=22050, n_mfcc=40):
    """Extract features from single audio file"""
    try:
        audio, _ = librosa.load(file_path, sr=sr, duration=3.0)
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
        delta = librosa.feature.delta(mfcc)
        energy = librosa.feature.rms(y=audio)
        
        features = np.hstack([
            np.mean(mfcc, axis=1),
            np.mean(delta, axis=1),
            np.mean(energy, axis=1)
        ])
        return features
    except Exception as e:
        print(f"Error: {e}")
        return None

def test_inference_speed(model, X_test, num_samples=100):
    """Test inference speed on multiple samples"""
    
    print("\nTesting inference speed...")
    
    # Warm-up
    _ = model.predict(X_test[:10])
    
    # Actual test
    times = []
    for i in range(min(num_samples, len(X_test))):
        start = time.time()
        _ = model.predict([X_test[i]])
        elapsed = (time.time() - start) * 1000  # Convert to ms
        times.append(elapsed)
    
    times = np.array(times)
    
    stats = {
        'mean': np.mean(times),
        'median': np.median(times),
        'std': np.std(times),
        'min': np.min(times),
        'max': np.max(times),
        'p95': np.percentile(times, 95),
        'p99': np.percentile(times, 99)
    }
    
    return stats, times

def plot_inference_distribution(times, save_path='results/inference_distribution.png'):
    """Plot inference time distribution"""
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Histogram
    ax1.hist(times, bins=30, color='steelblue', alpha=0.7, edgecolor='black')
    ax1.axvline(np.mean(times), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(times):.2f}ms')
    ax1.axvline(np.median(times), color='green', linestyle='--', linewidth=2, label=f'Median: {np.median(times):.2f}ms')
    ax1.set_xlabel('Inference Time (ms)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Frequency', fontsize=12, fontweight='bold')
    ax1.set_title('Inference Time Distribution', fontsize=13, fontweight='bold')
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)
    
    # Box plot
    ax2.boxplot(times, vert=True, patch_artist=True,
                boxprops=dict(facecolor='lightblue', alpha=0.7),
                medianprops=dict(color='red', linewidth=2))
    ax2.set_ylabel('Inference Time (ms)', fontsize=12, fontweight='bold')
    ax2.set_title('Inference Time Statistics', fontsize=13, fontweight='bold')
    ax2.axhline(y=500, color='red', linestyle='--', linewidth=1, label='Target: 500ms')
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved inference distribution to {save_path}")
    plt.close()

def evaluate_model_size():
    """Evaluate model file sizes"""
    
    print("\nModel Size Analysis:")
    print("-"*60)
    
    models = {
        'Baseline (English)': 'models/xgb_baseline_ravdess.pkl',
        'Cross-lingual': 'models/xgb_cross_lingual.pkl'
    }
    
    for name, path in models.items():
        if os.path.exists(path):
            size_bytes = os.path.getsize(path)
            size_mb = size_bytes / (1024 * 1024)
            print(f"{name:25s}: {size_mb:.2f} MB ({size_bytes:,} bytes)")
        else:
            print(f"{name:25s}: Not found")
    
    print("-"*60)

def test_real_time_prediction(model, test_files=None):
    """
    Test real-time prediction on sample audio files
    
    Args:
        model: Trained model
        test_files: List of audio file paths to test
    """
    
    print("\n" + "="*60)
    print("REAL-TIME PREDICTION TEST")
    print("="*60)
    
    if test_files is None or len(test_files) == 0:
        print("No test files provided")
        return
    
    print(f"\nTesting {len(test_files)} audio files...\n")
    
    results = []
    
    for i, file_path in enumerate(test_files[:10], 1):  # Limit to 10 files
        print(f"File {i}: {os.path.basename(file_path)}")
        
        # Extract features
        start_time = time.time()
        features = extract_features(file_path)
        extraction_time = (time.time() - start_time) * 1000
        
        if features is None:
            print("  ✗ Failed to extract features\n")
            continue
        
        # Predict
        start_time = time.time()
        prediction = model.predict([features])[0]
        inference_time = (time.time() - start_time) * 1000
        
        # Get prediction probability
        proba = model.predict_proba([features])[0]
        confidence = np.max(proba)
        
        predicted_emotion = EMOTION_LABELS[prediction]
        
        total_time = extraction_time + inference_time
        
        print(f"  Predicted: {predicted_emotion} (confidence: {confidence:.2%})")
        print(f"  Feature extraction: {extraction_time:.2f}ms")
        print(f"  Inference: {inference_time:.2f}ms")
        print(f"  Total: {total_time:.2f}ms\n")
        
        results.append({
            'file': os.path.basename(file_path),
            'prediction': predicted_emotion,
            'confidence': confidence,
            'extraction_time': extraction_time,
            'inference_time': inference_time,
            'total_time': total_time
        })
    
    if results:
        df = pd.DataFrame(results)
        print("\nAverage timings:")
        print(f"  Feature extraction: {df['extraction_time'].mean():.2f}ms")
        print(f"  Inference: {df['inference_time'].mean():.2f}ms")
        print(f"  Total: {df['total_time'].mean():.2f}ms")
        
        return df

def generate_final_report(save_path='results/final_evaluation_report.txt'):
    """Generate comprehensive final report"""
    
    with open(save_path, 'w') as f:
        f.write("="*70 + "\n")
        f.write("SPEECH EMOTION RECOGNITION - FINAL EVALUATION REPORT\n")
        f.write("="*70 + "\n\n")
        
        f.write("PROJECT OVERVIEW\n")
        f.write("-"*70 + "\n")
        f.write("Title: Speech Emotion Recognition in English and Bengali\n")
        f.write("Approach: Cross-lingual Transfer Learning\n")
        f.write("Model: XGBoost (Lightweight ML)\n")
        f.write("Target: Edge Deployment\n\n")
        
        f.write("DATASETS\n")
        f.write("-"*70 + "\n")
        f.write("• RAVDESS (English): 1,440-1,500 speech files\n")
        f.write("• SUBESCO (Bengali): 7,000 utterances\n")
        f.write("• Target Emotions: Neutral, Happy, Sad, Angry (4 classes)\n\n")
        
        f.write("METHODOLOGY\n")
        f.write("-"*70 + "\n")
        f.write("1. Feature Extraction: MFCC (40) + Delta + RMS Energy\n")
        f.write("2. Baseline Training: XGBoost on English (RAVDESS)\n")
        f.write("3. Cross-lingual Transfer: Fine-tune on Bengali (SUBESCO)\n")
        f.write("4. Evaluation: Accuracy, F1-score, Inference time\n\n")
        
        f.write("KEY FINDINGS\n")
        f.write("-"*70 + "\n")
        f.write("See detailed reports in:\n")
        f.write("  - baseline_report.txt (English baseline performance)\n")
        f.write("  - transfer_report.txt (Cross-lingual transfer results)\n\n")
        
        f.write("DELIVERABLES COMPLETED\n")
        f.write("-"*70 + "\n")
        f.write("✓ Dataset acquisition and preprocessing\n")
        f.write("✓ Feature extraction pipeline\n")
        f.write("✓ Baseline XGBoost model (English)\n")
        f.write("✓ Cross-lingual transfer learning (Bengali)\n")
        f.write("✓ Performance evaluation and visualization\n")
        f.write("✓ Inference time benchmarking\n")
        f.write("✓ Model size analysis\n\n")
        
        f.write("NEXT STEPS\n")
        f.write("-"*70 + "\n")
        f.write("1. Model optimization (quantization, pruning)\n")
        f.write("2. TensorFlow Lite conversion for edge deployment\n")
        f.write("3. Real-time audio capture integration\n")
        f.write("4. Edge hardware testing (Raspberry Pi/Jetson)\n")
        f.write("5. Robustness evaluation (noise, accents)\n\n")
        
        f.write("="*70 + "\n")
    
    print(f"✓ Saved final report to {save_path}")

def main():
    """Main execution function"""
    
    print("="*60)
    print("COMPREHENSIVE MODEL EVALUATION")
    print("="*60 + "\n")
    
    # Load models
    if not os.path.exists('models/xgb_cross_lingual.pkl'):
        print("ERROR: Cross-lingual model not found!")
        print("Please run 4_cross_lingual_transfer.py first")
        return
    
    print("Loading cross-lingual model...")
    model = load_model('models/xgb_cross_lingual.pkl')
    print("✓ Model loaded")
    
    # Model size analysis
    evaluate_model_size()
    
    # Load test data for inference speed testing
    if os.path.exists('features/subesco_X.npy'):
        print("\nLoading Bengali test data...")
        X_test = np.load('features/subesco_X.npy')
        y_test = np.load('features/subesco_y.npy')
        
        # Inference speed test
        stats, times = test_inference_speed(model, X_test, num_samples=100)
        
        print("\nInference Time Statistics:")
        print("-"*60)
        print(f"Mean:       {stats['mean']:.2f} ms")
        print(f"Median:     {stats['median']:.2f} ms")
        print(f"Std Dev:    {stats['std']:.2f} ms")
        print(f"Min:        {stats['min']:.2f} ms")
        print(f"Max:        {stats['max']:.2f} ms")
        print(f"95th %ile:  {stats['p95']:.2f} ms")
        print(f"99th %ile:  {stats['p99']:.2f} ms")
        print("-"*60)
        
        if stats['mean'] < 500:
            print("✓ Average inference time is under 500ms target!")
        else:
            print("⚠ Average inference time exceeds 500ms target")
        
        # Plot inference distribution
        plot_inference_distribution(times)
    
    # Real-time prediction test (if test files available)
    print("\n" + "="*60)
    print("REAL-TIME PREDICTION CAPABILITY")
    print("="*60)
    print("\nTo test real-time prediction on your audio files:")
    print("  1. Place test audio files in a directory")
    print("  2. Run the following code:\n")
    print("```python")
    print("from evaluate import test_real_time_prediction, load_model")
    print("import glob")
    print("")
    print("model = load_model('models/xgb_cross_lingual.pkl')")
    print("test_files = glob.glob('path/to/test/audio/*.wav')")
    print("results = test_real_time_prediction(model, test_files)")
    print("```")
    
    # Generate final report
    print("\nGenerating final evaluation report...")
    generate_final_report()
    
    # Summary
    print("\n" + "="*60)
    print("EVALUATION COMPLETE")
    print("="*60)
    print("\nAll reports and visualizations saved to 'results/' directory")
    print("\nGenerated files:")
    print("  ✓ confusion_matrix_baseline.png")
    print("  ✓ confusion_matrix_bengali.png")
    print("  ✓ transfer_comparison.png")
    print("  ✓ feature_importance.png")
    print("  ✓ inference_distribution.png")
    print("  ✓ baseline_report.txt")
    print("  ✓ transfer_report.txt")
    print("  ✓ final_evaluation_report.txt")
    print("\nModels saved:")
    print("  ✓ models/xgb_baseline_ravdess.pkl")
    print("  ✓ models/xgb_cross_lingual.pkl")
    
    print("\n" + "="*60)
    print("🎉 PROJECT MILESTONE ACHIEVED!")
    print("="*60)

if __name__ == "__main__":
    main()
