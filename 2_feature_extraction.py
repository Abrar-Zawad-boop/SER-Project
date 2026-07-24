"""
2_feature_extraction.py
Extract MFCC, Delta, and RMS Energy features from audio files
Save features for model training
"""

import os
import numpy as np
import pandas as pd
import librosa
from tqdm import tqdm
import pickle
import time

def extract_features(file_path, sr=22050, n_mfcc=40):
    """
    Extract MFCC + Delta + RMS Energy features from audio file
    
    Args:
        file_path: Path to audio file
        sr: Sample rate (default 22050 Hz)
        n_mfcc: Number of MFCC coefficients (default 40)
        
    Returns:
        Feature vector (numpy array)
    """
    try:
        # Load audio file
        audio, _ = librosa.load(file_path, sr=sr, duration=3.0)  # Limit to 3 seconds
        
        # Extract MFCC features
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
        
        # Extract Delta (first derivative) of MFCC
        delta = librosa.feature.delta(mfcc)
        
        # Extract RMS Energy
        energy = librosa.feature.rms(y=audio)
        
        # Compute mean across time axis for fixed-size representation
        mfcc_mean = np.mean(mfcc, axis=1)
        delta_mean = np.mean(delta, axis=1)
        energy_mean = np.mean(energy, axis=1)
        
        # Concatenate all features
        features = np.hstack([mfcc_mean, delta_mean, energy_mean])
        
        return features
        
    except Exception as e:
        print(f"Error processing {file_path}: {str(e)}")
        return None

def extract_enhanced_features(file_path, sr=22050, n_mfcc=40):
    """
    Extract enhanced feature set with additional acoustic features
    
    Args:
        file_path: Path to audio file
        sr: Sample rate
        n_mfcc: Number of MFCC coefficients
        
    Returns:
        Enhanced feature vector
    """
    try:
        audio, _ = librosa.load(file_path, sr=sr, duration=3.0)
        
        # Basic features
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
        delta = librosa.feature.delta(mfcc)
        delta2 = librosa.feature.delta(mfcc, order=2)  # Second derivative
        
        # Energy features
        energy = librosa.feature.rms(y=audio)
        
        # Spectral features
        spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)
        spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr)
        zero_crossing_rate = librosa.feature.zero_crossing_rate(audio)
        
        # Aggregate features (mean and std)
        features = np.hstack([
            np.mean(mfcc, axis=1),
            np.std(mfcc, axis=1),
            np.mean(delta, axis=1),
            np.mean(delta2, axis=1),
            np.mean(energy, axis=1),
            np.std(energy, axis=1),
            np.mean(spectral_centroid, axis=1),
            np.mean(spectral_rolloff, axis=1),
            np.mean(zero_crossing_rate, axis=1)
        ])
        
        return features
        
    except Exception as e:
        print(f"Error processing {file_path}: {str(e)}")
        return None

def process_dataset(df, output_dir='features', feature_type='basic'):
    """
    Process entire dataset and extract features
    
    Args:
        df: DataFrame with file information
        output_dir: Directory to save extracted features
        feature_type: 'basic' or 'enhanced'
        
    Returns:
        Features (X) and labels (y)
    """
    os.makedirs(output_dir, exist_ok=True)
    
    features_list = []
    labels_list = []
    metadata_list = []
    failed_files = []
    
    extraction_fn = extract_enhanced_features if feature_type == 'enhanced' else extract_features
    
    print(f"\nExtracting {feature_type} features from {len(df)} audio files...")
    print("This may take several minutes...\n")
    
    start_time = time.time()
    
    # Use tqdm for progress bar
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing"):
        features = extraction_fn(row['filepath'])
        
        if features is not None:
            features_list.append(features)
            labels_list.append(row['label'])
            metadata_list.append({
                'filepath': row['filepath'],
                'emotion': row['emotion'],
                'dataset': row['dataset'],
                'language': row['language']
            })
        else:
            failed_files.append(row['filepath'])
    
    elapsed_time = time.time() - start_time
    
    # Convert to numpy arrays
    X = np.array(features_list)
    y = np.array(labels_list)
    
    print(f"\n✓ Feature extraction complete!")
    print(f"  Processed: {len(features_list)} files")
    print(f"  Failed: {len(failed_files)} files")
    print(f"  Time taken: {elapsed_time:.2f} seconds ({elapsed_time/len(df):.3f} sec/file)")
    print(f"  Feature shape: {X.shape}")
    
    return X, y, metadata_list, failed_files

def save_features(X, y, metadata, dataset_name, output_dir='features'):
    """Save extracted features to disk"""
    
    # Save features and labels
    np.save(os.path.join(output_dir, f'{dataset_name}_X.npy'), X)
    np.save(os.path.join(output_dir, f'{dataset_name}_y.npy'), y)
    
    # Save metadata
    metadata_df = pd.DataFrame(metadata)
    metadata_df.to_csv(os.path.join(output_dir, f'{dataset_name}_metadata.csv'), index=False)
    
    print(f"✓ Saved features to {output_dir}/{dataset_name}_*.npy")

def main():
    """Main execution function"""
    
    print("="*60)
    print("SPEECH EMOTION RECOGNITION - FEATURE EXTRACTION")
    print("="*60 + "\n")
    
    # Load file list
    if not os.path.exists('datasets/file_list.csv'):
        print("ERROR: file_list.csv not found!")
        print("Please run 1_data_loader.py first")
        return
    
    df = pd.read_csv('datasets/file_list.csv')
    print(f"Loaded {len(df)} file entries")
    
    # Separate by dataset
    ravdess_df = df[df['dataset'] == 'RAVDESS']
    subesco_df = df[df['dataset'] == 'SUBESCO']
    
    print(f"\nRAVDESS (English): {len(ravdess_df)} files")
    print(f"SUBESCO (Bengali): {len(subesco_df)} files")
    
    # Choose feature type
    feature_type = 'basic'  # Change to 'enhanced' for more features
    print(f"\nUsing feature type: {feature_type}")
    
    # Process RAVDESS
    if len(ravdess_df) > 0:
        print("\n" + "-"*60)
        print("Processing RAVDESS (English)...")
        print("-"*60)
        X_rav, y_rav, meta_rav, failed_rav = process_dataset(
            ravdess_df, 
            output_dir='features',
            feature_type=feature_type
        )
        save_features(X_rav, y_rav, meta_rav, 'ravdess')
        
        if failed_rav:
            print(f"\nFailed files ({len(failed_rav)}):")
            for f in failed_rav[:5]:  # Show first 5
                print(f"  - {f}")
    
    # Process SUBESCO
    if len(subesco_df) > 0:
        print("\n" + "-"*60)
        print("Processing SUBESCO (Bengali)...")
        print("-"*60)
        X_sub, y_sub, meta_sub, failed_sub = process_dataset(
            subesco_df, 
            output_dir='features',
            feature_type=feature_type
        )
        save_features(X_sub, y_sub, meta_sub, 'subesco')
        
        if failed_sub:
            print(f"\nFailed files ({len(failed_sub)}):")
            for f in failed_sub[:5]:
                print(f"  - {f}")
    
    # Feature statistics
    print("\n" + "="*60)
    print("FEATURE EXTRACTION SUMMARY")
    print("="*60)
    
    if len(ravdess_df) > 0:
        print(f"\nRAVDESS features: {X_rav.shape}")
        print(f"  Feature dimension: {X_rav.shape[1]}")
        print(f"  Samples: {X_rav.shape[0]}")
    
    if len(subesco_df) > 0:
        print(f"\nSUBESCO features: {X_sub.shape}")
        print(f"  Feature dimension: {X_sub.shape[1]}")
        print(f"  Samples: {X_sub.shape[0]}")
    
    print("\n✓ Feature extraction complete!")
    print("Next step: Run 3_train_baseline.py")

if __name__ == "__main__":
    main()
