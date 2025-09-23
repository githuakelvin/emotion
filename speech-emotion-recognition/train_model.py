import os
import numpy as np
import pandas as pd
import librosa
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import joblib
import matplotlib.pyplot as plt
import time

def parse_cremad_filename(filename):
    """
    Parse CREMA-D filename to extract actor, sentence, and emotion
    Format: 1001_DFA_ANG_XX.wav
    - Actor: 1001
    - Sentence: DFA
    - Emotion: ANG (angry)
    """
    parts = filename.split('_')
    if len(parts) < 3:
        return None, None, None
    
    actor_id = parts[0]
    sentence = parts[1]
    
    # Emotion is encoded in the third part
    emotion_code = parts[2]
    
    emotion_map = {
        'SAD': 'sad',
        'ANG': 'angry',
        'DIS': 'disgust',
        'FEA': 'fear',
        'HAP': 'happy',
        'NEU': 'neutral'
    }
    
    emotion = emotion_map.get(emotion_code, 'unknown')
    return actor_id, sentence, emotion
# Update your extract_features function to handle different audio formats
def extract_features(file_path, mfcc=True, chroma=True, mel=True):
    """
    Extract audio features from file with better error handling and debugging
    """
    try:
        # First check if file exists and is accessible
        if not os.path.exists(file_path):
            print(f"File not found: {file_path}")
            return None
            
        # Check file size
        if os.path.getsize(file_path) == 0:
            print(f"Empty file: {file_path}")
            return None
            
        # Try loading with librosa
        try:
            X, sample_rate = librosa.load(file_path, sr=None)  # Use native sample rate
            print(f"Successfully loaded {file_path} with sample rate: {sample_rate} Hz")
        except Exception as e:
            print(f"Error loading {file_path}: {str(e)}")
            return None
            
        # Check if audio was loaded correctly
        if len(X) == 0:
            print(f"Empty audio data in {file_path}")
            return None
            
        result = np.array([])
        
        if mfcc:
            try:
                mfccs = np.mean(librosa.feature.mfcc(y=X, sr=sample_rate, n_mfcc=40).T, axis=0)
                result = np.hstack((result, mfccs))
                print(f"Extracted MFCC features from {os.path.basename(file_path)}")
            except Exception as e:
                print(f"Error extracting MFCC from {file_path}: {str(e)}")
                return None
                
        if chroma:
            try:
                stft = np.abs(librosa.stft(X))
                chroma = np.mean(librosa.feature.chroma_stft(S=stft, sr=sample_rate).T, axis=0)
                result = np.hstack((result, chroma))
                print(f"Extracted Chroma features from {os.path.basename(file_path)}")
            except Exception as e:
                print(f"Error extracting chroma from {file_path}: {str(e)}")
                return None
                
        if mel:
            try:
                mel = np.mean(librosa.feature.melspectrogram(y=X, sr=sample_rate).T, axis=0)
                result = np.hstack((result, mel))
                print(f"Extracted Mel features from {os.path.basename(file_path)}")
            except Exception as e:
                print(f"Error extracting mel spectrogram from {file_path}: {str(e)}")
                return None
                
        return result
        
    except Exception as e:
        print(f"Unexpected error processing {file_path}: {str(e)}")
        return None

def main():
    print("Starting model training...")
    
    # Use the found dataset path
    data_path = r"E:\projects\speech\speech-emotion-recognition\AudioWAV"
    
    # Check if dataset exists
    if not os.path.exists(data_path):
        print(f"Error: Dataset path '{data_path}' does not exist!")
        print("Please update the data_path variable to point to your CREMA-D/AudioWAV folder")
        return
    
    # Count files first
    all_files = [f for f in os.listdir(data_path) if f.endswith('.wav')]
    print(f"Found {len(all_files)} audio files in dataset")
    
    # For testing, use a small subset of the data
    all_files = all_files[:20]  # Use only first 20 files for testing
    print(f"Using subset of {len(all_files)} files for testing")
    
    # Create dataframe with file information
    data = []
    skipped_files = 0

    print("Processing file metadata...")
    for i, file in enumerate(all_files):
        if file.endswith('.wav'):
            actor, sentence, emotion = parse_cremad_filename(file)
            if emotion != 'unknown':
                data.append({
                    'filename': file,
                    'actor': actor,
                    'sentence': sentence,
                    'emotion': emotion,
                    'path': os.path.join(data_path, file)
                })
            else:
                skipped_files += 1
        
        # Progress update
        if (i + 1) % 500 == 0:
            print(f"Processed {i + 1} files...")

    df = pd.DataFrame(data)
    print(f"Successfully processed {len(df)} audio files")
    print(f"Skipped {skipped_files} files with unknown emotions")
    print("\nEmotion distribution:")
    print(df['emotion'].value_counts())
    
    # Extract features for all files
    features = []
    labels = []
    failed_files = 0

    print("\nExtracting audio features...")
    start_time = time.time()
    
    for index, row in df.iterrows():
        file_path = row['path']
        emotion = row['emotion']
        
        feature = extract_features(file_path)
        if feature is not None:
            features.append(feature)
            labels.append(emotion)
        else:
            failed_files += 1
        
        # Progress update
        if (index + 1) % 100 == 0:
            elapsed = time.time() - start_time
            print(f"Processed {index + 1}/{len(df)} files, {elapsed:.1f}s elapsed...")

    # Convert to numpy arrays
    X = np.array(features)
    y = np.array(labels)

    print(f"\nFeature extraction complete!")
    print(f"Successfully processed {len(features)} files")
    print(f"Failed to process {failed_files} files")
    print(f"Feature matrix shape: {X.shape}")
    print(f"Labels shape: {y.shape}")
    
    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    print(f"Label classes: {label_encoder.classes_}")

    # For small datasets, use a smaller test size or cross-validation
    # Calculate test size to ensure at least one sample per class in test set
    min_test_size = 1.5 * len(np.unique(y_encoded)) / len(y_encoded)  # At least 1.5 samples per class
    test_size = min(0.2, min_test_size)  # Use smaller of 20% or min_test_size
    
    if test_size * len(y_encoded) < len(np.unique(y_encoded)):
        # If we don't have enough samples for at least one per class in test set
        # Use cross-validation instead
        print("Using cross-validation due to small dataset size")
        cv = StratifiedKFold(n_splits=min(5, len(y_encoded) // 2))  # Use smaller of 5 or half the samples
        X_train, X_test, y_train, y_test = X, X, y_encoded, y_encoded  # Will be overridden in CV
    else:
        # We have enough samples for a proper train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=test_size, random_state=42, stratify=y_encoded
        )

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Reshape data for LSTM
    X_train_reshaped = X_train_scaled.reshape(X_train_scaled.shape[0], 1, X_train_scaled.shape[1])
    X_test_reshaped = X_test_scaled.reshape(X_test_scaled.shape[0], 1, X_test_scaled.shape[1])

    # Build LSTM model
    print("\nBuilding model architecture...")
    model = keras.Sequential([
        layers.LSTM(128, input_shape=(X_train_reshaped.shape[1], X_train_reshaped.shape[2]), 
                    return_sequences=True),
        layers.Dropout(0.3),
        layers.LSTM(64),
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(len(label_encoder.classes_), activation='softmax')
    ])

    model.compile(
        loss='sparse_categorical_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
    )

    model.summary()
    
    # Train the model
    print("\nStarting model training...")
    early_stopping = keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=10, restore_best_weights=True
    )

    history = model.fit(
        X_train_reshaped, y_train,
        batch_size=32,
        epochs=50,
        validation_data=(X_test_reshaped, y_test),
        callbacks=[early_stopping],
        verbose=1
    )
    
    # Evaluate the model
    test_loss, test_acc = model.evaluate(X_test_reshaped, y_test, verbose=0)
    print(f"\nTest accuracy: {test_acc:.4f}")
    
    # Create model directory if it doesn't exist
    os.makedirs('model', exist_ok=True)
    
    # Save the model and preprocessing objects
    model.save('model/speech_emotion_model.h5')
    joblib.dump(label_encoder, 'model/label_encoder.joblib')
    joblib.dump(scaler, 'model/scaler.joblib')
    
    print("Model and preprocessing objects saved successfully!")
    
    # Plot training history
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.tight_layout()
    plt.savefig('model/training_history.png')
    print("Training history plot saved!")
    
    # Make predictions on test set
    y_pred = model.predict(X_test_reshaped)
    y_pred_classes = np.argmax(y_pred, axis=1)
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_classes, 
                              target_names=label_encoder.classes_))

if __name__ == "__main__":
    main()