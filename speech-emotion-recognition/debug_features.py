import os
import librosa
import numpy as np

def debug_extract_features(file_path):
    """
    Debug version of extract_features with detailed error reporting
    """
    try:
        print(f"Processing: {file_path}")
        
        # Try to load the audio file
        X, sample_rate = librosa.load(file_path, res_type='kaiser_fast')
        print(f"  Successfully loaded audio: shape={X.shape}, sr={sample_rate}")
        
        result = np.array([])
        
        # Test MFCC extraction
        try:
            mfccs = np.mean(librosa.feature.mfcc(y=X, sr=sample_rate, n_mfcc=40).T, axis=0)
            result = np.hstack((result, mfccs))
            print(f"  MFCC extracted: shape={mfccs.shape}")
        except Exception as e:
            print(f"  MFCC failed: {e}")
            return None
            
        # Test Chroma extraction
        try:
            stft = np.abs(librosa.stft(X))
            chroma = np.mean(librosa.feature.chroma_stft(S=stft, sr=sample_rate).T, axis=0)
            result = np.hstack((result, chroma))
            print(f"  Chroma extracted: shape={chroma.shape}")
        except Exception as e:
            print(f"  Chroma failed: {e}")
            return None
            
        # Test Mel extraction
        try:
            mel = np.mean(librosa.feature.melspectrogram(y=X, sr=sample_rate).T, axis=0)
            result = np.hstack((result, mel))
            print(f"  Mel extracted: shape={mel.shape}")
        except Exception as e:
            print(f"  Mel failed: {e}")
            return None
            
        print(f"  Final feature shape: {result.shape}")
        return result
        
    except Exception as e:
        print(f"  ERROR processing {file_path}: {e}")
        return None

# Test with a single file
data_path = "CREMA-D/AudioWAV"
test_files = [f for f in os.listdir(data_path) if f.endswith('.wav')][:3]  # Test first 3 files

print("Testing feature extraction on sample files...")
for file in test_files:
    file_path = os.path.join(data_path, file)
    features = debug_extract_features(file_path)
    print("-" * 50)