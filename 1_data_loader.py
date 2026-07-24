"""
1_data_loader.py
Load and analyze RAVDESS (English) and SUBESCO (Bengali) datasets
Filter to 4 target emotions: Neutral, Happy, Sad, Angry
"""

import os
import glob
from collections import Counter
import pandas as pd

# Emotion mappings for RAVDESS
# RAVDESS filename format: 03-01-{emotion}-01-01-01-24.wav
# Emotion codes: 01=neutral, 03=happy, 04=sad, 05=angry
RAVDESS_EMOTION_MAP = {
    '01': 'neutral',
    '03': 'happy',
    '04': 'sad',
    '05': 'angry'
}

# Numerical encoding for modeling
EMOTION_TO_LABEL = {
    'neutral': 0,
    'happy': 1,
    'sad': 2,
    'angry': 3
}

def parse_ravdess_filename(filepath):
    """
    Parse RAVDESS filename to extract emotion
    Format: Modality-VocalChannel-Emotion-EmotionIntensity-Statement-Repetition-Actor.wav
    Example: 03-01-05-02-01-01-12.wav
    """
    filename = os.path.basename(filepath)
    parts = filename.split('-')
    
    if len(parts) >= 3:
        emotion_code = parts[2]
        if emotion_code in RAVDESS_EMOTION_MAP:
            return RAVDESS_EMOTION_MAP[emotion_code]
    return None

def load_ravdess_dataset(base_path='./datasets/RAVDESS'):
    """
    Load RAVDESS dataset and filter to target emotions
    
    Args:
        base_path: Path to RAVDESS dataset directory
        
    Returns:
        List of dictionaries with filepath, emotion, and label
    """
    print("Loading RAVDESS dataset...")
    
    audio_files = []
    actor_dirs = glob.glob(os.path.join(base_path, 'Actor_*'))
    
    if not actor_dirs:
        print(f"ERROR: No Actor folders found in {base_path}")
        print(f"Please ensure RAVDESS dataset is extracted to: {base_path}")
        return []
    
    for actor_dir in actor_dirs:
        wav_files = glob.glob(os.path.join(actor_dir, '*.wav'))
        
        for wav_file in wav_files:
            emotion = parse_ravdess_filename(wav_file)
            
            if emotion:  # Only include our 4 target emotions
                audio_files.append({
                    'filepath': wav_file,
                    'emotion': emotion,
                    'label': EMOTION_TO_LABEL[emotion],
                    'dataset': 'RAVDESS',
                    'language': 'English'
                })
    
    print(f"Found {len(audio_files)} RAVDESS files with target emotions")
    return audio_files

def load_subesco_dataset(base_path='./datasets/SUBESCO'):
    """
    Load SUBESCO (Bengali) dataset and filter to target emotions
    
    Note: Adjust this function based on SUBESCO's actual file structure
    SUBESCO may use different naming conventions or metadata files
    
    Args:
        base_path: Path to SUBESCO dataset directory
        
    Returns:
        List of dictionaries with filepath, emotion, and label
    """
    print("Loading SUBESCO dataset...")
    
    audio_files = []
    
    # Common SUBESCO patterns (adjust based on actual dataset structure)
    # Option 1: Files in subdirectories by emotion
    emotion_dirs = {
        'neutral': 'Neutral',
        'happy': 'Happy', 
        'sad': 'Sad',
        'angry': 'Angry'
    }
    
    # Try to find files by emotion subdirectories
    for emotion, dir_name in emotion_dirs.items():
        emotion_path = os.path.join(base_path, dir_name)
        if os.path.exists(emotion_path):
            wav_files = glob.glob(os.path.join(emotion_path, '*.wav'))
            for wav_file in wav_files:
                audio_files.append({
                    'filepath': wav_file,
                    'emotion': emotion,
                    'label': EMOTION_TO_LABEL[emotion],
                    'dataset': 'SUBESCO',
                    'language': 'Bengali'
                })
    
    # Option 2: All files in one directory with emotion in filename
    if not audio_files:
        all_wav_files = glob.glob(os.path.join(base_path, '**/*.wav'), recursive=True)
        
        for wav_file in all_wav_files:
            filename_lower = os.path.basename(wav_file).lower()
            
            # Check filename for emotion keywords
            detected_emotion = None
            for emotion in EMOTION_TO_LABEL.keys():
                if emotion in filename_lower:
                    detected_emotion = emotion
                    break
            
            if detected_emotion:
                audio_files.append({
                    'filepath': wav_file,
                    'emotion': detected_emotion,
                    'label': EMOTION_TO_LABEL[detected_emotion],
                    'dataset': 'SUBESCO',
                    'language': 'Bengali'
                })
    
    print(f"Found {len(audio_files)} SUBESCO files with target emotions")
    
    if not audio_files:
        print(f"WARNING: No SUBESCO files found in {base_path}")
        print("Please check the dataset structure and update this script accordingly")
    
    return audio_files

def analyze_dataset(data_list):
    """Print statistics about the loaded dataset"""
    if not data_list:
        print("No data to analyze")
        return
    
    df = pd.DataFrame(data_list)
    
    print("\n" + "="*60)
    print("DATASET STATISTICS")
    print("="*60)
    
    print(f"\nTotal files: {len(df)}")
    
    print("\nEmotions distribution:")
    emotion_counts = df['emotion'].value_counts()
    for emotion, count in emotion_counts.items():
        percentage = (count / len(df)) * 100
        print(f"  {emotion.capitalize():10s}: {count:4d} ({percentage:.1f}%)")
    
    print("\nDataset distribution:")
    dataset_counts = df['dataset'].value_counts()
    for dataset, count in dataset_counts.items():
        print(f"  {dataset}: {count} files")
    
    print("\nLanguage distribution:")
    lang_counts = df['language'].value_counts()
    for lang, count in lang_counts.items():
        print(f"  {lang}: {count} files")
    
    print("="*60 + "\n")

def main():
    """Main execution function"""
    
    print("="*60)
    print("SPEECH EMOTION RECOGNITION - DATA LOADER")
    print("="*60 + "\n")
    
    # Load datasets
    ravdess_data = load_ravdess_dataset()
    subesco_data = load_subesco_dataset()
    
    # Combine datasets
    all_data = ravdess_data + subesco_data
    
    if not all_data:
        print("\nERROR: No data loaded! Please check:")
        print("1. Dataset paths are correct")
        print("2. Datasets are properly extracted")
        print("3. File permissions are set correctly")
        return
    
    # Analyze combined data
    analyze_dataset(all_data)
    
    # Save file list for next steps
    df = pd.DataFrame(all_data)
    df.to_csv('datasets/file_list.csv', index=False)
    print(f"Saved file list to: datasets/file_list.csv")
    
    # Separate train/test info
    print("\nRECOMMENDED SPLIT:")
    print(f"  RAVDESS (English): Use for initial training")
    print(f"  SUBESCO (Bengali): Use for fine-tuning and evaluation")
    print(f"  Suggested split: 80% train, 20% test for each dataset")
    
    print("\n✓ Data loading complete! Ready for feature extraction.")
    print("Next step: Run 2_feature_extraction.py")

if __name__ == "__main__":
    main()
