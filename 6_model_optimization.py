
import os
import numpy as np
import pickle
import time
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

EMOTION_LABELS = ['Neutral', 'Happy', 'Sad', 'Angry']

def load_model(path):
    with open(path, 'rb') as f:
        return pickle.load(f)

def load_features(name='subesco'):
    X = np.load(f'features/{name}_X.npy')
    y = np.load(f'features/{name}_y.npy')
    return X, y

def get_model_size(path):
    size_mb = os.path.getsize(path) / (1024 * 1024)
    return size_mb

def create_pruned_model(original, n_trees, X_train, y_train):
    """Create model with fewer trees"""
    print(f"\nPruning to {n_trees} trees...")
    model = XGBClassifier(
        n_estimators=n_trees,
        max_depth=6,
        learning_rate=0.1,
        random_state=42,
        use_label_encoder=False,
        eval_metric='mlogloss',
        verbosity=0
    )
    model.fit(X_train, y_train)
    return model

def create_edge_model(X_train, y_train):
    """Ultra-lightweight for edge devices"""
    print("\nCreating edge-optimized model...")
    model = XGBClassifier(
        n_estimators=50,
        max_depth=4,
        learning_rate=0.1,
        random_state=42,
        use_label_encoder=False,
        eval_metric='mlogloss',
        verbosity=0
    )
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test, name):
    """Evaluate performance"""
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='macro')
    
    # Timing
    times = []
    for i in range(min(100, len(X_test))):
        start = time.time()
        _ = model.predict([X_test[i]])
        times.append((time.time() - start) * 1000)
    
    return {
        'name': name,
        'accuracy': accuracy,
        'f1': f1,
        'time_ms': np.mean(times)
    }

def plot_results(results, save_path='results/optimization_comparison.png'):
    """Plot comparison"""
    os.makedirs('results', exist_ok=True)
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10))
    
    names = [r['name'] for r in results]
    acc = [r['accuracy'] for r in results]
    sizes = [r['size_mb'] for r in results]
    times = [r['time_ms'] for r in results]
    f1s = [r['f1'] for r in results]
    
    colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12']
    
    ax1.barh(names, acc, color=colors, alpha=0.7)
    ax1.set_xlabel('Accuracy', fontweight='bold')
    ax1.set_title('Accuracy', fontweight='bold')
    ax1.axvline(0.7, color='red', linestyle='--', label='Target')
    ax1.legend()
    for i, v in enumerate(acc):
        ax1.text(v+0.01, i, f'{v:.3f}', va='center')
    
    ax2.barh(names, sizes, color=colors, alpha=0.7)
    ax2.set_xlabel('Size (MB)', fontweight='bold')
    ax2.set_title('Model Size', fontweight='bold')
    for i, v in enumerate(sizes):
        ax2.text(v+0.05, i, f'{v:.2f}', va='center')
    
    ax3.barh(names, times, color=colors, alpha=0.7)
    ax3.set_xlabel('Time (ms)', fontweight='bold')
    ax3.set_title('Inference Speed', fontweight='bold')
    ax3.axvline(500, color='red', linestyle='--', label='Target')
    ax3.legend()
    for i, v in enumerate(times):
        ax3.text(v+1, i, f'{v:.2f}', va='center')
    
    ax4.barh(names, f1s, color=colors, alpha=0.7)
    ax4.set_xlabel('F1 Score', fontweight='bold')
    ax4.set_title('F1 Score', fontweight='bold')
    for i, v in enumerate(f1s):
        ax4.text(v+0.01, i, f'{v:.3f}', va='center')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved to {save_path}")
    plt.close()

def main():
    print("="*60)
    print("MODEL OPTIMIZATION FOR EDGE DEPLOYMENT")
    print("="*60 + "\n")
    
    # Load original
    print("Loading original model...")
    original = load_model('models/xgb_cross_lingual.pkl')
    orig_size = get_model_size('models/xgb_cross_lingual.pkl')
    print(f"✓ Original: {orig_size:.2f} MB")
    
    # Load data
    X, y = load_features('subesco')
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    os.makedirs('models/optimized', exist_ok=True)
    results = []
    
    # 1. Original
    print("\n" + "="*60)
    print("ORIGINAL MODEL")
    print("="*60)
    orig_results = evaluate_model(original, X_test, y_test, "Original")
    orig_results['size_mb'] = orig_size
    results.append(orig_results)
    print(f"Accuracy: {orig_results['accuracy']:.4f}")
    print(f"Size: {orig_size:.2f} MB")
    print(f"Time: {orig_results['time_ms']:.2f} ms")
    
    # 2. Pruned 100
    print("\n" + "="*60)
    print("PRUNED (100 trees)")
    print("="*60)
    pruned_100 = create_pruned_model(original, 100, X_train, y_train)
    path_100 = 'models/optimized/xgb_pruned_100.pkl'
    with open(path_100, 'wb') as f:
        pickle.dump(pruned_100, f)
    size_100 = get_model_size(path_100)
    res_100 = evaluate_model(pruned_100, X_test, y_test, "Pruned (100)")
    res_100['size_mb'] = size_100
    results.append(res_100)
    print(f"Accuracy: {res_100['accuracy']:.4f}")
    print(f"Size: {size_100:.2f} MB ({orig_size/size_100:.1f}x smaller)")
    
    # 3. Pruned 50
    print("\n" + "="*60)
    print("PRUNED (50 trees)")
    print("="*60)
    pruned_50 = create_pruned_model(original, 50, X_train, y_train)
    path_50 = 'models/optimized/xgb_pruned_50.pkl'
    with open(path_50, 'wb') as f:
        pickle.dump(pruned_50, f)
    size_50 = get_model_size(path_50)
    res_50 = evaluate_model(pruned_50, X_test, y_test, "Pruned (50)")
    res_50['size_mb'] = size_50
    results.append(res_50)
    print(f"Accuracy: {res_50['accuracy']:.4f}")
    print(f"Size: {size_50:.2f} MB ({orig_size/size_50:.1f}x smaller)")
    
    # 4. Edge optimized
    print("\n" + "="*60)
    print("EDGE-OPTIMIZED")
    print("="*60)
    edge = create_edge_model(X_train, y_train)
    path_edge = 'models/optimized/xgb_edge_optimized.pkl'
    with open(path_edge, 'wb') as f:
        pickle.dump(edge, f)
    size_edge = get_model_size(path_edge)
    res_edge = evaluate_model(edge, X_test, y_test, "Edge-Optimized")
    res_edge['size_mb'] = size_edge
    results.append(res_edge)
    print(f"Accuracy: {res_edge['accuracy']:.4f}")
    print(f"Size: {size_edge:.2f} MB ({orig_size/size_edge:.1f}x smaller)")
    
    # Plot and report
    print("\n" + "="*60)
    print("GENERATING REPORTS")
    print("="*60)
    plot_results(results)
    
    # Save report
    with open('results/optimization_report.txt', 'w') as f:
        f.write("="*70 + "\n")
        f.write("MODEL OPTIMIZATION REPORT\n")
        f.write("="*70 + "\n\n")
        f.write(f"{'Model':<20} {'Accuracy':>10} {'F1':>8} {'Size':>10} {'Time':>10}\n")
        f.write("-"*70 + "\n")
        for r in results:
            f.write(f"{r['name']:<20} {r['accuracy']:>10.4f} {r['f1']:>8.4f} "
                   f"{r['size_mb']:>9.2f}MB {r['time_ms']:>9.2f}ms\n")
        f.write("="*70 + "\n")
    
    print("\n" + "="*60)
    print("✅ OPTIMIZATION COMPLETE!")
    print("="*60)
    print("\nFiles saved:")
    print("  • models/optimized/xgb_pruned_100.pkl")
    print("  • models/optimized/xgb_pruned_50.pkl")
    print("  • models/optimized/xgb_edge_optimized.pkl")
    print("  • results/optimization_comparison.png")
    print("  • results/optimization_report.txt")
    print("\n🚀 Ready for edge deployment!")

if __name__ == "__main__":
    main()