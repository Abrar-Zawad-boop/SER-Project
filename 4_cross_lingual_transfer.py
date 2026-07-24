"""
4_cross_lingual_transfer.py
Fine-tune baseline model on SUBESCO (Bengali) dataset
Demonstrates cross-lingual transfer learning from English to Bengali
"""

import os
import numpy as np
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import seaborn as sns
import time

# Emotion labels
EMOTION_LABELS = ['Neutral', 'Happy', 'Sad', 'Angry']

def load_features(dataset_name, features_dir='features'):
    """Load extracted features"""
    X = np.load(os.path.join(features_dir, f'{dataset_name}_X.npy'))
    y = np.load(os.path.join(features_dir, f'{dataset_name}_y.npy'))
    return X, y

def load_baseline_model(model_path='models/xgb_baseline_ravdess.pkl'):
    """Load pre-trained baseline model"""
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    return model

def evaluate_pretrained_on_bengali(model, X_test, y_test):
    """
    Evaluate pre-trained English model on Bengali data (zero-shot)
    This shows performance without fine-tuning
    """
    print("\n" + "-"*60)
    print("Zero-shot evaluation (English model on Bengali data)")
    print("-"*60)
    
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='macro')
    
    print(f"Accuracy (zero-shot): {accuracy:.4f}")
    print(f"Macro F1 (zero-shot): {f1:.4f}")
    
    return accuracy, f1, y_pred

def fine_tune_on_bengali(pretrained_model, X_train, y_train, X_test, y_test):
    """
    Fine-tune pre-trained model on Bengali data
    
    Args:
        pretrained_model: Model trained on English data
        X_train, y_train: Bengali training data
        X_test, y_test: Bengali test data
        
    Returns:
        Fine-tuned model and metrics
    """
    print("\n" + "-"*60)
    print("Fine-tuning on Bengali data (Cross-lingual transfer)")
    print("-"*60)
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    
    # Get the booster from pre-trained model for warm start
    start_time = time.time()
    
    # Continue training from pretrained model
    pretrained_model.fit(
        X_train, y_train, 
        xgb_model=pretrained_model.get_booster()
    )
    
    fine_tune_time = time.time() - start_time
    
    print(f"✓ Fine-tuning completed in {fine_tune_time:.2f} seconds")
    
    # Predictions
    y_pred_train = pretrained_model.predict(X_train)
    y_pred_test = pretrained_model.predict(X_test)
    
    # Metrics
    train_accuracy = accuracy_score(y_train, y_pred_train)
    test_accuracy = accuracy_score(y_test, y_pred_test)
    train_f1 = f1_score(y_train, y_pred_train, average='macro')
    test_f1 = f1_score(y_test, y_pred_test, average='macro')
    
    # Inference time
    start_time = time.time()
    _ = pretrained_model.predict(X_test[:100])
    inference_time = (time.time() - start_time) / 100 * 1000
    
    metrics = {
        'train_accuracy': train_accuracy,
        'test_accuracy': test_accuracy,
        'train_f1': train_f1,
        'test_f1': test_f1,
        'fine_tune_time': fine_tune_time,
        'inference_time_ms': inference_time
    }
    
    return pretrained_model, y_pred_test, metrics

def train_from_scratch_on_bengali(X_train, y_train, X_test, y_test):
    """
    Train new model from scratch on Bengali data (for comparison)
    """
    print("\n" + "-"*60)
    print("Training from scratch on Bengali data (baseline comparison)")
    print("-"*60)
    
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
    
    start_time = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start_time
    
    print(f"✓ Training completed in {training_time:.2f} seconds")
    
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='macro')
    
    print(f"Accuracy (from scratch): {accuracy:.4f}")
    print(f"Macro F1 (from scratch): {f1:.4f}")
    
    return model, accuracy, f1

def plot_comparison(zero_shot_acc, fine_tuned_acc, scratch_acc, 
                   zero_shot_f1, fine_tuned_f1, scratch_f1,
                   save_path='results/transfer_comparison.png'):
    """Plot comparison of different approaches"""
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    approaches = ['Zero-shot\n(English only)', 'Fine-tuned\n(Transfer)', 'From Scratch\n(Bengali only)']
    accuracies = [zero_shot_acc, fine_tuned_acc, scratch_acc]
    f1_scores = [zero_shot_f1, fine_tuned_f1, scratch_f1]
    
    colors = ['#ff7f0e', '#2ca02c', '#1f77b4']
    
    # Accuracy comparison
    bars1 = ax1.bar(approaches, accuracies, color=colors, alpha=0.7, edgecolor='black')
    ax1.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
    ax1.set_title('Accuracy Comparison', fontsize=13, fontweight='bold')
    ax1.set_ylim([0, 1.0])
    ax1.axhline(y=0.7, color='red', linestyle='--', linewidth=1, label='Target (70%)')
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # F1 comparison
    bars2 = ax2.bar(approaches, f1_scores, color=colors, alpha=0.7, edgecolor='black')
    ax2.set_ylabel('Macro F1 Score', fontsize=12, fontweight='bold')
    ax2.set_title('F1 Score Comparison', fontsize=13, fontweight='bold')
    ax2.set_ylim([0, 1.0])
    ax2.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar in bars2:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved comparison plot to {save_path}")
    plt.close()

def plot_confusion_matrix(y_true, y_pred, title, save_path):
    """Plot confusion matrix"""
    
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
                xticklabels=EMOTION_LABELS,
                yticklabels=EMOTION_LABELS)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved confusion matrix to {save_path}")
    plt.close()

def generate_report(metrics, zero_shot_metrics, scratch_metrics, 
                   y_test, y_pred, save_path='results/transfer_report.txt'):
    """Generate comprehensive transfer learning report"""
    
    report = classification_report(y_test, y_pred,
                                   target_names=EMOTION_LABELS,
                                   digits=3)
    
    with open(save_path, 'w') as f:
        f.write("="*60 + "\n")
        f.write("CROSS-LINGUAL TRANSFER LEARNING REPORT\n")
        f.write("Model: XGBoost with Transfer Learning\n")
        f.write("Source: RAVDESS (English) → Target: SUBESCO (Bengali)\n")
        f.write("="*60 + "\n\n")
        
        f.write("APPROACH COMPARISON\n")
        f.write("-"*60 + "\n")
        f.write(f"Zero-shot (English only):\n")
        f.write(f"  Accuracy: {zero_shot_metrics[0]:.4f}\n")
        f.write(f"  Macro F1: {zero_shot_metrics[1]:.4f}\n\n")
        
        f.write(f"Fine-tuned (Transfer Learning):\n")
        f.write(f"  Accuracy: {metrics['test_accuracy']:.4f}\n")
        f.write(f"  Macro F1: {metrics['test_f1']:.4f}\n")
        f.write(f"  Fine-tune Time: {metrics['fine_tune_time']:.2f} seconds\n\n")
        
        f.write(f"From Scratch (Bengali only):\n")
        f.write(f"  Accuracy: {scratch_metrics[0]:.4f}\n")
        f.write(f"  Macro F1: {scratch_metrics[1]:.4f}\n\n")
        
        # Calculate improvement
        improvement = metrics['test_accuracy'] - scratch_metrics[0]
        f.write(f"Transfer Learning Gain: {improvement:+.4f} ({improvement/scratch_metrics[0]*100:+.2f}%)\n")
        f.write("\n")
        
        f.write("FINE-TUNED MODEL PERFORMANCE\n")
        f.write("-"*60 + "\n")
        f.write(f"Training Accuracy:   {metrics['train_accuracy']:.4f}\n")
        f.write(f"Test Accuracy:       {metrics['test_accuracy']:.4f}\n")
        f.write(f"Training Macro F1:   {metrics['train_f1']:.4f}\n")
        f.write(f"Test Macro F1:       {metrics['test_f1']:.4f}\n")
        f.write(f"Inference Time:      {metrics['inference_time_ms']:.2f} ms/sample\n")
        f.write("\n")
        
        f.write("PER-CLASS PERFORMANCE (Fine-tuned Model)\n")
        f.write("-"*60 + "\n")
        f.write(report)
        f.write("\n")
        
        f.write("="*60 + "\n")
    
    print(f"✓ Saved transfer learning report to {save_path}")

def main():
    """Main execution function"""
    
    print("="*60)
    print("CROSS-LINGUAL TRANSFER LEARNING")
    print("English (RAVDESS) → Bengali (SUBESCO)")
    print("="*60 + "\n")
    
    # Check prerequisites
    if not os.path.exists('models/xgb_baseline_ravdess.pkl'):
        print("ERROR: Baseline model not found!")
        print("Please run 3_train_baseline.py first")
        return
    
    if not os.path.exists('features/subesco_X.npy'):
        print("ERROR: SUBESCO features not found!")
        print("Please run 2_feature_extraction.py first")
        return
    
    # Load Bengali data
    print("Loading SUBESCO (Bengali) features...")
    X_bengali, y_bengali = load_features('subesco')
    print(f"✓ Loaded {len(X_bengali)} Bengali samples")
    
    # Check class distribution
    print("\nBengali class distribution:")
    unique, counts = np.unique(y_bengali, return_counts=True)
    for label, count in zip(unique, counts):
        print(f"  {EMOTION_LABELS[label]:10s}: {count:4d} ({count/len(y_bengali)*100:.1f}%)")
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_bengali, y_bengali, test_size=0.2, random_state=42, stratify=y_bengali
    )
    
    print(f"\nBengali Train/Test split (80/20):")
    print(f"  Training set: {len(X_train)} samples")
    print(f"  Test set:     {len(X_test)} samples")
    
    # Load pre-trained English model
    print("\nLoading pre-trained English model...")
    pretrained_model = load_baseline_model()
    print("✓ Loaded baseline model")
    
    # 1. Zero-shot evaluation (English model on Bengali)
    zero_acc, zero_f1, y_pred_zero = evaluate_pretrained_on_bengali(
        pretrained_model, X_test, y_test
    )
    
    # 2. Fine-tune on Bengali
    fine_tuned_model, y_pred_fine, fine_metrics = fine_tune_on_bengali(
        pretrained_model, X_train, y_train, X_test, y_test
    )
    
    # 3. Train from scratch on Bengali (comparison)
    scratch_model, scratch_acc, scratch_f1 = train_from_scratch_on_bengali(
        X_train, y_train, X_test, y_test
    )
    
    # Results summary
    print("\n" + "="*60)
    print("RESULTS SUMMARY")
    print("="*60)
    
    print("\nApproach Comparison:")
    print("-"*60)
    print(f"{'Approach':<30} {'Accuracy':>12} {'Macro F1':>12}")
    print("-"*60)
    print(f"{'Zero-shot (English only)':<30} {zero_acc:>12.4f} {zero_f1:>12.4f}")
    print(f"{'Fine-tuned (Transfer)':<30} {fine_metrics['test_accuracy']:>12.4f} {fine_metrics['test_f1']:>12.4f}")
    print(f"{'From Scratch (Bengali only)':<30} {scratch_acc:>12.4f} {scratch_f1:>12.4f}")
    print("-"*60)
    
    improvement = fine_metrics['test_accuracy'] - scratch_acc
    print(f"\nTransfer Learning Gain: {improvement:+.4f} ({improvement/scratch_acc*100:+.2f}%)")
    
    # Check targets
    print("\n" + "="*60)
    print("TARGET EVALUATION")
    print("="*60)
    
    if fine_metrics['test_accuracy'] >= 0.70:
        print("✓ Accuracy target (>70%) ACHIEVED!")
    else:
        print(f"⚠ Accuracy: {fine_metrics['test_accuracy']:.2%} (target: >70%)")
    
    if fine_metrics['inference_time_ms'] < 500:
        print("✓ Inference time target (<500ms) ACHIEVED!")
    else:
        print(f"⚠ Inference time: {fine_metrics['inference_time_ms']:.2f}ms (target: <500ms)")
    
    # Save fine-tuned model
    os.makedirs('models', exist_ok=True)
    model_path = 'models/xgb_cross_lingual.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(fine_tuned_model, f)
    print(f"\n✓ Saved fine-tuned model to {model_path}")
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    plot_comparison(
        zero_acc, fine_metrics['test_accuracy'], scratch_acc,
        zero_f1, fine_metrics['test_f1'], scratch_f1
    )
    
    plot_confusion_matrix(
        y_test, y_pred_fine,
        'Confusion Matrix - Fine-tuned Model (Bengali)',
        'results/confusion_matrix_bengali.png'
    )
    
    generate_report(
        fine_metrics, (zero_acc, zero_f1), (scratch_acc, scratch_f1),
        y_test, y_pred_fine
    )
    
    print("\n" + "="*60)
    print("Cross-lingual transfer learning complete!")
    print("Next step: Run 5_evaluate.py for comprehensive evaluation")
    print("="*60)

if __name__ == "__main__":
    main()
