import os
import numpy as np
import pandas as pd
import librosa
import librosa.display
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import tempfile

def extract_features(file_path, mfcc=True, chroma=True, mel=True):
    """
    Extract audio features from file
    """
    try:
        X, sample_rate = librosa.load(file_path, res_type='kaiser_fast')
        result = np.array([])
        
        if mfcc:
            mfccs = np.mean(librosa.feature.mfcc(y=X, sr=sample_rate, n_mfcc=40).T, axis=0)
            result = np.hstack((result, mfccs))
            
        if chroma:
            stft = np.abs(librosa.stft(X))
            chroma = np.mean(librosa.feature.chroma_stft(S=stft, sr=sample_rate).T, axis=0)
            result = np.hstack((result, chroma))
            
        if mel:
            mel = np.mean(librosa.feature.melspectrogram(y=X, sr=sample_rate).T, axis=0)
            result = np.hstack((result, mel))
            
        return result
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

def predict_emotion_from_audio(file_path, model, scaler, label_encoder):
    """
    Predict emotion from an audio file
    Returns:
        tuple: (emotion, confidence, prediction)
    """
    # Initialize default return values
    default_return = ("Error processing audio file", 0.0, None)
    
    try:
        # Extract features
        features = extract_features(file_path)
        if features is None:
            return default_return
        
        # Ensure features is a numpy array
        features = np.array(features)
        if features.size == 0:
            return default_return
            
        # Scale features
        try:
            features_scaled = scaler.transform(features.reshape(1, -1))
        except Exception as e:
            print(f"Error scaling features: {e}")
            return default_return
        
        # Reshape for model
        try:
            features_reshaped = features_scaled.reshape(1, 1, features_scaled.shape[1])
        except Exception as e:
            print(f"Error reshaping features: {e}")
            return default_return
        
        # Predict
        try:
            prediction = model.predict(features_reshaped, verbose=0)
            predicted_class = np.argmax(prediction, axis=1)
            emotion = label_encoder.inverse_transform(predicted_class)[0]
            confidence = float(np.max(prediction))  # Convert numpy float to Python float
            return emotion, confidence, prediction
        except Exception as e:
            print(f"Error during prediction: {e}")
            return default_return
            
    except Exception as e:
        print(f"Unexpected error in predict_emotion_from_audio: {e}")
        return default_return

def create_audio_visualization(file_path):
    """
    Create visualization for the audio file
    """
    # Load audio file
    y, sr = librosa.load(file_path)
    
    # Create figure with subplots
    fig, ax = plt.subplots(3, 1, figsize=(10, 8))
    
    # Waveplot
    librosa.display.waveshow(y, sr=sr, ax=ax[0])
    ax[0].set_title('Audio Waveform')
    ax[0].set_xlabel('Time')
    ax[0].set_ylabel('Amplitude')
    
    # Spectrogram
    D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
    img = librosa.display.specshow(D, y_axis='linear', x_axis='time', sr=sr, ax=ax[1])
    ax[1].set_title('Spectrogram')
    fig.colorbar(img, ax=ax[1], format="%+2.f dB")
    
    # MFCC
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    img2 = librosa.display.specshow(mfccs, x_axis='time', sr=sr, ax=ax[2])
    ax[2].set_title('MFCC')
    fig.colorbar(img2, ax=ax[2])
    
    plt.tight_layout()
    return fig

def analyze_audio_characteristics(audio_path):
    """
    Analyze various audio characteristics and return a detailed explanation
    """
    try:
        # Load audio file
        y, sr = librosa.load(audio_path, sr=None)
        
        # Calculate audio features
        duration = librosa.get_duration(y=y, sr=sr)
        rms_energy = np.sqrt(np.mean(y**2))  # Root Mean Square energy
        zero_crossing_rate = np.mean(librosa.feature.zero_crossing_rate(y))
        
        # Spectral features
        spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
        spectral_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))
        
        # Pitch and tempo
        pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
        pitch_mean = np.mean(pitches[pitches > 0]) if np.any(pitches > 0) else 0
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        
        # Build analysis
        analysis = "## Audio Characteristics Analysis\n\n"
        analysis += f"- **Duration**: {duration:.2f} seconds\n"
        analysis += f"- **Energy Level**: {'High' if rms_energy > 0.1 else 'Moderate' if rms_energy > 0.05 else 'Low'}\n"
        analysis += f"- **Voice Quality**: {'Clear' if zero_crossing_rate < 0.1 else 'Breathy' if zero_crossing_rate < 0.2 else 'Harsh'}\n"
        analysis += f"- **Pitch Range**: {'High' if pitch_mean > 500 else 'Medium' if pitch_mean > 200 else 'Low'}\n"
        analysis += f"- **Speech Rate**: {'Fast' if tempo > 150 else 'Moderate' if tempo > 100 else 'Slow'}\n"
        
        return analysis
    except Exception as e:
        print(f"Error in audio analysis: {e}")
        return "## Audio Characteristics Analysis\n\n*Detailed audio analysis could not be completed.*"

def analyze_emotion_pattern(prediction, label_encoder, audio_path=None):
    """
    Analyze emotion patterns and provide detailed explanations
    
    Args:
        prediction: Model's prediction output
        label_encoder: Label encoder used for emotion classes
        audio_path: Path to the audio file for additional analysis
        
    Returns:
        dict: Dictionary containing analysis results
    """
    # Get emotion probabilities
    emotion_probs = {}
    for i, emotion in enumerate(label_encoder.classes_):
        emotion_probs[emotion] = float(prediction[0][i])  # Convert numpy float to Python float
    
    # Sort emotions by probability
    sorted_emotions = sorted(emotion_probs.items(), key=lambda x: x[1], reverse=True)
    
    # Get top 3 emotions and their probabilities
    top_emotion, top_prob = sorted_emotions[0]
    second_emotion, second_prob = sorted_emotions[1] if len(sorted_emotions) > 1 else (None, 0)
    third_emotion, third_prob = sorted_emotions[2] if len(sorted_emotions) > 2 else (None, 0)
    
    # Emotion interpretation
    emotion_descriptions = {
        'happy': 'happiness and positive energy',
        'sad': 'sadness or melancholy',
        'angry': 'anger or frustration',
        'neutral': 'a neutral or calm state',
        'fearful': 'fear or anxiety',
        'disgust': 'disgust or discomfort',
        'surprised': 'surprise or excitement'
    }
    
    # Generate detailed analysis
    analysis = {
        'primary_emotion': top_emotion,
        'primary_confidence': top_prob,
        'secondary_emotions': [
            {'emotion': second_emotion, 'probability': second_prob} if second_emotion else None,
            {'emotion': third_emotion, 'probability': third_prob} if third_emotion else None
        ],
        'intensity': 'strong' if top_prob > 0.7 else 'moderate' if top_prob > 0.5 else 'mild',
        'description': f"The analysis suggests a {emotion_descriptions.get(top_emotion, top_emotion)} "
                      f"with {top_prob*100:.1f}% confidence."
    }
    
    # Add context based on emotion
    if top_emotion in ['happy', 'excited']:
        analysis['context'] = ("This positive emotional state is often associated with feelings of "
                             "satisfaction, joy, or contentment. It suggests the speaker is in a good "
                             "emotional space.")
    elif top_emotion in ['sad', 'angry', 'fearful']:
        analysis['context'] = ("This emotional state might indicate some level of distress or discomfort. "
                             "While it's normal to experience these emotions, if they persist, it might be "
                             "helpful to discuss them with someone you trust.")
    else:
        analysis['context'] = ("This emotional state is within the normal range of human experience. "
                             "Emotions naturally fluctuate throughout the day and in response to different situations.")
    
    # Add audio characteristics if path is provided
    if audio_path and os.path.exists(audio_path):
        analysis['audio_characteristics'] = analyze_audio_characteristics(audio_path)
    
    return analysis