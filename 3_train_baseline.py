"""
3_train_baseline.py
Train baseline XGBoost model on RAVDESS (English) dataset
"""

import os
import numpy as np
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import seaborn as sns
import time

# Emotion labels
EMOTION_LABELS = ['Neutral', 'Happy', 'Sad', 'Angry']

def load_features(dataset_name='ravdess', features_dir='features'):
    """Load extracted features"""
    X = np.load(os.path.join(features_dir, f'{dataset_name}_X.npy'))
    y = np.load(os.path.join(features_dir, f'{dataset_name}_y.npy'))
    return X, y

def train_xgboost_baseline(X_train, y_train, X_test, y_test):
    """
    Train XGBoost baseline model
    
    Args:
        X_train, y_train: Training data
        X_test, y_test: Test data
        
    Returns:
        Trained model and metrics
    """
    print("\nTraining XGBoost baseline model...")
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Feature dimension: {X_train.shape[1]}")
    
    # Initialize model
    model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        use_label_encoder=False,
        eval_metric='mlogloss',
        verbosity=0
    )
    
    # Train with timing
    start_time = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start_time
    
    print(f"✓ Training completed in {training_time:.2f} seconds")
    
    # Predictions
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    # Metrics
    train_accuracy = accuracy_score(y_train, y_pred_train)
    test_accuracy = accuracy_score(y_test, y_pred_test)
    train_f1 = f1_score(y_train, y_pred_train, average='macro')
    test_f1 = f1_score(y_test, y_pred_test, average='macro')
    
    # Inference time test
    start_time = time.time()
    _ = model.predict(X_test[:100])
    inference_time = (time.time() - start_time) / 100 * 1000  # ms per sample
    
    metrics = {
        'train_accuracy': train_accuracy,
        'test_accuracy': test_accuracy,
        'train_f1': train_f1,
        'test_f1': test_f1,
        'training_time': training_time,
        'inference_time_ms': inference_time
    }
    
    return model, y_pred_test, metrics

def plot_confusion_matrix(y_true, y_pred, save_path='results/confusion_matrix_baseline.png'):
    """Plot and save confusion matrix"""
    os.makedirs('results', exist_ok=True)
    
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=EMOTION_LABELS, 
                yticklabels=EMOTION_LABELS)
    plt.title('Confusion Matrix - Baseline Model (RAVDESS)', fontsize=14, fontweight='bold')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved confusion matrix to {save_path}")
    plt.close()

def plot_feature_importance(model, save_path='results/feature_importance.png'):
    """Plot feature importance"""
    
    importance = model.feature_importances_
    indices = np.argsort(importance)[-20:]  # Top 20 features
    
    plt.figure(figsize=(10, 8))
    plt.barh(range(len(indices)), importance[indices], color='steelblue')
    plt.yticks(range(len(indices)), [f'Feature {i}' for i in indices])
    plt.xlabel('Importance Score')
    plt.title('Top 20 Most Important Features', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved feature importance to {save_path}")
    plt.close()

def generate_report(metrics, y_test, y_pred, save_path='results/baseline_report.txt'):
    """Generate and save detailed performance report"""
    
    report = classification_report(y_test, y_pred, 
                                   target_names=EMOTION_LABELS, 
                                   digits=3)
    
    with open(save_path, 'w') as f:
        f.write("="*60 + "\n")
        f.write("BASELINE MODEL PERFORMANCE REPORT\n")
        f.write("Model: XGBoost\n")
        f.write("Dataset: RAVDESS (English)\n")
        f.write("="*60 + "\n\n")
        
        f.write("OVERALL METRICS\n")
        f.write("-"*60 + "\n")
        f.write(f"Training Accuracy:   {metrics['train_accuracy']:.4f}\n")
        f.write(f"Test Accuracy:       {metrics['test_accuracy']:.4f}\n")
        f.write(f"Training Macro F1:   {metrics['train_f1']:.4f}\n")
        f.write(f"Test Macro F1:       {metrics['test_f1']:.4f}\n")
        f.write(f"Training Time:       {metrics['training_time']:.2f} seconds\n")
        f.write(f"Inference Time:      {metrics['inference_time_ms']:.2f} ms/sample\n")
        f.write("\n")
        
        f.write("PER-CLASS PERFORMANCE\n")
        f.write("-"*60 + "\n")
        f.write(report)
        f.write("\n")
        
        f.write("="*60 + "\n")
    
    print(f"✓ Saved performance report to {save_path}")

def main():
    """Main execution function"""
    
    print("="*60)
    print("BASELINE MODEL TRAINING (RAVDESS - ENGLISH)")
    print("="*60 + "\n")
    
    # Check if features exist
    if not os.path.exists('features/ravdess_X.npy'):
        print("ERROR: RAVDESS features not found!")
        print("Please run 2_feature_extraction.py first")
        return
    
    # Load features
    print("Loading RAVDESS features...")
    X, y = load_features('ravdess')
    print(f"✓ Loaded {len(X)} samples with {X.shape[1]} features")
    
    # Check class distribution
    print("\nClass distribution:")
    unique, counts = np.unique(y, return_counts=True)
    for label, count in zip(unique, counts):
        print(f"  {EMOTION_LABELS[label]:10s}: {count:4d} ({count/len(y)*100:.1f}%)")
    
    # Train/test split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nTrain/Test split (80/20):")
    print(f"  Training set: {len(X_train)} samples")
    print(f"  Test set:     {len(X_test)} samples")
    
    # Train model
    print("\n" + "-"*60)
    model, y_pred, metrics = train_xgboost_baseline(X_train, y_train, X_test, y_test)
    print("-"*60)
    
    # Display results
    print("\n" + "="*60)
    print("TRAINING RESULTS")
    print("="*60)
    print(f"\nTraining Accuracy:   {metrics['train_accuracy']:.4f}")
    print(f"Test Accuracy:       {metrics['test_accuracy']:.4f}")
    print(f"Training Macro F1:   {metrics['train_f1']:.4f}")
    print(f"Test Macro F1:       {metrics['test_f1']:.4f}")
    print(f"Training Time:       {metrics['training_time']:.2f} seconds")
    print(f"Inference Time:      {metrics['inference_time_ms']:.2f} ms/sample")
    
    # Detailed classification report
    print("\n" + "-"*60)
    print("DETAILED CLASSIFICATION REPORT")
    print("-"*60)
    print(classification_report(y_test, y_pred, target_names=EMOTION_LABELS, digits=3))
    
    # Save model
    os.makedirs('models', exist_ok=True)
    model_path = 'models/xgb_baseline_ravdess.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"✓ Saved model to {model_path}")
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    plot_confusion_matrix(y_test, y_pred)
    plot_feature_importance(model)
    generate_report(metrics, y_test, y_pred)
    
    # Performance summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    
    if metrics['test_accuracy'] >= 0.70:
        print("✓ Target accuracy (>70%) ACHIEVED!")
    else:
        print("⚠ Target accuracy (>70%) not yet reached")
        print("  Consider: more data, hyperparameter tuning, or enhanced features")
    
    if metrics['inference_time_ms'] < 500:
        print("✓ Inference time target (<500ms) ACHIEVED!")
    else:
        print("⚠ Inference time above target")
    
    print("\nBaseline model training complete!")
    print("Next step: Run 4_cross_lingual_transfer.py")

if __name__ == "__main__":
    main()
