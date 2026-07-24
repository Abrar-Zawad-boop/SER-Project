
import os
import numpy as np
import pandas as pd
import pickle
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

EMOTION_LABELS = ['Neutral', 'Happy', 'Sad', 'Angry']

def load_features(dataset_name='subesco'):
    """Load full features"""
    X = np.load(f'features/{dataset_name}_X.npy')
    y = np.load(f'features/{dataset_name}_y.npy')
    return X, y

def split_features(X):
    """
    Split 81D feature vector into components:
    - MFCC: dimensions 0-39 (40 features)
    - Delta: dimensions 40-79 (40 features)
    - Energy: dimension 80 (1 feature)
    """
    mfcc = X[:, 0:40]      # First 40
    delta = X[:, 40:80]    # Next 40
    energy = X[:, 80:81]   # Last 1
    
    return mfcc, delta, energy

def train_and_evaluate(X_train, y_train, X_test, y_test, name):
    """Train model and return metrics"""
    
    model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        random_state=42,
        use_label_encoder=False,
        eval_metric='mlogloss',
        verbosity=0
    )
    
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='macro')
    
    return {
        'name': name,
        'features': X_train.shape[1],
        'accuracy': accuracy,
        'f1_score': f1
    }

def feature_ablation_study():
    """Run complete feature ablation study"""
    
    print("="*60)
    print("FEATURE ABLATION STUDY")
    print("="*60 + "\n")
    
    # Load data
    print("Loading features...")
    X, y = load_features('subesco')
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Split into components
    mfcc_train, delta_train, energy_train = split_features(X_train)
    mfcc_test, delta_test, energy_test = split_features(X_test)
    
    print(f"✓ Data loaded: {len(X_train)} train, {len(X_test)} test\n")
    
    results = []
    
    # Experiment 1: Full model (baseline)
    print("1. Testing MFCC + Delta + Energy (Full Model)...")
    result = train_and_evaluate(X_train, y_train, X_test, y_test, 
                                "MFCC + Delta + Energy")
    results.append(result)
    print(f"   Accuracy: {result['accuracy']:.4f}, F1: {result['f1_score']:.4f}\n")
    
    # Experiment 2: MFCC only
    print("2. Testing MFCC Only...")
    result = train_and_evaluate(mfcc_train, y_train, mfcc_test, y_test, 
                                "MFCC Only")
    results.append(result)
    print(f"   Accuracy: {result['accuracy']:.4f}, F1: {result['f1_score']:.4f}\n")
    
    # Experiment 3: MFCC + Delta
    print("3. Testing MFCC + Delta...")
    X_train_md = np.hstack([mfcc_train, delta_train])
    X_test_md = np.hstack([mfcc_test, delta_test])
    result = train_and_evaluate(X_train_md, y_train, X_test_md, y_test, 
                                "MFCC + Delta")
    results.append(result)
    print(f"   Accuracy: {result['accuracy']:.4f}, F1: {result['f1_score']:.4f}\n")
    
    # Experiment 4: MFCC + Energy
    print("4. Testing MFCC + Energy...")
    X_train_me = np.hstack([mfcc_train, energy_train])
    X_test_me = np.hstack([mfcc_test, energy_test])
    result = train_and_evaluate(X_train_me, y_train, X_test_me, y_test, 
                                "MFCC + Energy")
    results.append(result)
    print(f"   Accuracy: {result['accuracy']:.4f}, F1: {result['f1_score']:.4f}\n")
    
    # Experiment 5: Delta + Energy
    print("5. Testing Delta + Energy...")
    X_train_de = np.hstack([delta_train, energy_train])
    X_test_de = np.hstack([delta_test, energy_test])
    result = train_and_evaluate(X_train_de, y_train, X_test_de, y_test, 
                                "Delta + Energy")
    results.append(result)
    print(f"   Accuracy: {result['accuracy']:.4f}, F1: {result['f1_score']:.4f}\n")
    
    # Experiment 6: Delta only
    print("6. Testing Delta Only...")
    result = train_and_evaluate(delta_train, y_train, delta_test, y_test, 
                                "Delta Only")
    results.append(result)
    print(f"   Accuracy: {result['accuracy']:.4f}, F1: {result['f1_score']:.4f}\n")
    
    # Experiment 7: Energy only
    print("7. Testing Energy Only...")
    result = train_and_evaluate(energy_train, y_train, energy_test, y_test, 
                                "Energy Only")
    results.append(result)
    print(f"   Accuracy: {result['accuracy']:.4f}, F1: {result['f1_score']:.4f}\n")
    
    return results

def plot_ablation_results(results, save_path='results/feature_ablation.png'):
    """Plot feature ablation results"""
    
    os.makedirs('results', exist_ok=True)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    names = [r['name'] for r in results]
    accuracies = [r['accuracy'] for r in results]
    f1_scores = [r['f1_score'] for r in results]
    
    # Sort by accuracy
    sorted_indices = sorted(range(len(accuracies)), key=lambda i: accuracies[i], reverse=True)
    names = [names[i] for i in sorted_indices]
    accuracies = [accuracies[i] for i in sorted_indices]
    f1_scores = [f1_scores[i] for i in sorted_indices]
    
    # Color code: full model in blue, others in shades
    colors = ['#2ecc71' if 'MFCC + Delta + Energy' in name else '#3498db' for name in names]
    
    # Accuracy plot
    bars1 = ax1.barh(names, accuracies, color=colors, alpha=0.8, edgecolor='black')
    ax1.set_xlabel('Accuracy', fontsize=12, fontweight='bold')
    ax1.set_title('Feature Ablation - Accuracy', fontsize=14, fontweight='bold')
    ax1.axvline(x=0.7, color='red', linestyle='--', linewidth=1, label='Target (70%)')
    ax1.legend()
    ax1.grid(axis='x', alpha=0.3)
    
    for i, v in enumerate(accuracies):
        ax1.text(v + 0.01, i, f'{v:.3f}', va='center', fontweight='bold')
    
    # F1 Score plot
    bars2 = ax2.barh(names, f1_scores, color=colors, alpha=0.8, edgecolor='black')
    ax2.set_xlabel('Macro F1 Score', fontsize=12, fontweight='bold')
    ax2.set_title('Feature Ablation - F1 Score', fontsize=14, fontweight='bold')
    ax2.grid(axis='x', alpha=0.3)
    
    for i, v in enumerate(f1_scores):
        ax2.text(v + 0.01, i, f'{v:.3f}', va='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved plot to {save_path}")
    plt.close()

def generate_ablation_report(results, save_path='results/ablation_report.txt'):
    """Generate detailed ablation report"""
    
    with open(save_path, 'w') as f:
        f.write("="*70 + "\n")
        f.write("FEATURE ABLATION STUDY REPORT\n")
        f.write("="*70 + "\n\n")
        
        f.write("EXPERIMENTAL SETUP\n")
        f.write("-"*70 + "\n")
        f.write("Model: XGBoost (n_estimators=200, max_depth=6)\n")
        f.write("Dataset: SUBESCO (Bengali)\n")
        f.write("Train/Test Split: 80/20\n")
        f.write("Random Seed: 42\n\n")
        
        f.write("RESULTS\n")
        f.write("-"*70 + "\n")
        f.write(f"{'Feature Combination':<30} {'Dims':>6} {'Accuracy':>10} {'F1':>8}\n")
        f.write("-"*70 + "\n")
        
        # Sort by accuracy
        sorted_results = sorted(results, key=lambda x: x['accuracy'], reverse=True)
        
        baseline = sorted_results[0]
        for r in sorted_results:
            f.write(f"{r['name']:<30} {r['features']:>6} "
                   f"{r['accuracy']:>10.4f} {r['f1_score']:>8.4f}\n")
        
        f.write("\n" + "="*70 + "\n")
        f.write("ANALYSIS\n")
        f.write("="*70 + "\n\n")
        
        f.write(f"Best Combination: {baseline['name']}\n")
        f.write(f"  Accuracy: {baseline['accuracy']:.4f}\n")
        f.write(f"  F1 Score: {baseline['f1_score']:.4f}\n\n")
        
        # Calculate contribution
        f.write("FEATURE CONTRIBUTION ANALYSIS\n")
        f.write("-"*70 + "\n")
        
        full_model = next(r for r in results if r['name'] == 'MFCC + Delta + Energy')
        
        for r in results:
            if r['name'] != full_model['name']:
                diff = full_model['accuracy'] - r['accuracy']
                f.write(f"{r['name']:<30} → {diff:+.4f} ({diff/full_model['accuracy']*100:+.2f}%)\n")
        
        f.write("\n" + "="*70 + "\n")
        f.write("KEY FINDINGS\n")
        f.write("="*70 + "\n\n")
        
        # Find MFCC only result
        mfcc_only = next(r for r in results if r['name'] == 'MFCC Only')
        mfcc_delta = next(r for r in results if r['name'] == 'MFCC + Delta')
        
        f.write(f"1. MFCC is the most important feature:\n")
        f.write(f"   MFCC Only: {mfcc_only['accuracy']:.4f}\n")
        f.write(f"   Full Model: {full_model['accuracy']:.4f}\n")
        f.write(f"   MFCC contributes ~{mfcc_only['accuracy']/full_model['accuracy']*100:.1f}% of performance\n\n")
        
        delta_contribution = mfcc_delta['accuracy'] - mfcc_only['accuracy']
        f.write(f"2. Delta features add {delta_contribution:+.4f} accuracy\n\n")
        
        energy_contribution = full_model['accuracy'] - mfcc_delta['accuracy']
        f.write(f"3. Energy features add {energy_contribution:+.4f} accuracy\n\n")
        
        f.write("="*70 + "\n")
    
    print(f"✓ Saved report to {save_path}")

def main():
    print("="*60)
    print("ABLATION STUDY - FEATURE ANALYSIS")
    print("="*60 + "\n")
    
    # Run feature ablation
    results = feature_ablation_study()
    
    # Generate visualizations
    print("\n" + "="*60)
    print("GENERATING REPORTS")
    print("="*60)
    plot_ablation_results(results)
    generate_ablation_report(results)
    
    # Summary table
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60 + "\n")
    
    df = pd.DataFrame(results)
    df = df.sort_values('accuracy', ascending=False)
    print(df.to_string(index=False))
    
    print("\n" + "="*60)
    print("✅ ABLATION STUDY COMPLETE!")
    print("="*60)
    print("\nFiles saved:")
    print("  • results/feature_ablation.png")
    print("  • results/ablation_report.txt")

if __name__ == "__main__":
    main()