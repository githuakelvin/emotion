import numpy as np
import pyaudio
import queue
import threading
import time
from typing import Dict, List, Optional, Tuple
import warnings
import wave
from dataclasses import dataclass
from datetime import datetime

import librosa
import numpy as np
import sounddevice as sd
from streamlit.runtime.scriptrunner import add_script_run_ctx

# Suppress ALSA warnings
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Constants
SAMPLE_RATE = 22050  # Sample rate in Hz
CHUNK_SIZE = 1024  # Number of frames per buffer
SILENCE_THRESHOLD = 0.01  # Threshold to detect silence
MAX_RECORDING_SECONDS = 10  # Maximum recording duration

@dataclass
class EmotionDataPoint:
    """Data class to store emotion data points with timestamps."""
    timestamp: datetime
    emotions: Dict[str, float]
    audio_data: np.ndarray

class RealTimeAnalyzer:
    """Class for real-time emotion analysis from microphone input."""
    
    def __init__(self, model, sample_rate: int = SAMPLE_RATE, chunk_size: int = CHUNK_SIZE):
        """Initialize the real-time analyzer.
        
        Args:
            model: Pre-trained emotion recognition model
            sample_rate: Audio sample rate in Hz
            chunk_size: Number of frames per buffer
        """
        self.model = model
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.audio_queue = queue.Queue()
        self.emotion_history: List[EmotionDataPoint] = []
        self.is_recording = False
        self.recording_thread = None
        self.processing_thread = None
        self.lock = threading.Lock()
        
    def start_recording(self):
        """Start the recording and processing threads."""
        if self.is_recording:
            warnings.warn("Recording is already in progress.")
            return
            
        self.is_recording = True
        self.recording_thread = threading.Thread(target=self._record_audio)
        self.processing_thread = threading.Thread(target=self._process_audio)
        
        # Add script run context for Streamlit
        try:
            add_script_run_ctx(self.recording_thread)
            add_script_run_ctx(self.processing_thread)
        except Exception as e:
            warnings.warn(f"Could not add script run context: {e}")
        
        self.recording_thread.start()
        self.processing_thread.start()
        
    def stop_recording(self):
        """Stop the recording and processing threads."""
        self.is_recording = False
        if self.recording_thread:
            self.recording_thread.join()
        if self.processing_thread:
            self.processing_thread.join()
    
    def _record_audio(self):
        """Record audio from the microphone and add it to the queue."""
        try:
            audio_interface = pyaudio.PyAudio()
            stream = audio_interface.open(
                format=pyaudio.paFloat32,
                channels=1,
                rate=self.sample_rate,
                input=True,
                frames_per_buffer=self.chunk_size,
                stream_callback=self._audio_callback
            )
            
            stream.start_stream()
            
            while self.is_recording:
                time.sleep(0.1)
                
            stream.stop_stream()
            stream.close()
            audio_interface.terminate()
            
        except Exception as e:
            warnings.warn(f"Error in recording thread: {e}")
            self.is_recording = False
    
    def _audio_callback(self, in_data, frame_count, time_info, status):
        """Callback function for audio stream."""
        if status:
            warnings.warn(f"Audio stream status: {status}")
        
        try:
            audio_data = np.frombuffer(in_data, dtype=np.float32)
            if np.abs(audio_data).mean() > SILENCE_THRESHOLD:
                self.audio_queue.put(audio_data)
        except Exception as e:
            warnings.warn(f"Error in audio callback: {e}")
            
        return (None, pyaudio.paContinue)
    
    def _process_audio(self):
        """Process audio data from the queue and predict emotions."""
        buffer = np.array([], dtype=np.float32)
        
        while self.is_recording or not self.audio_queue.empty():
            try:
                # Get audio data from queue with timeout
                try:
                    audio_chunk = self.audio_queue.get(timeout=0.1)
                    buffer = np.append(buffer, audio_chunk)
                except queue.Empty:
                    continue
                
                # Process when we have enough data (at least 1 second)
                if len(buffer) >= self.sample_rate * 1:  # 1 second of audio
                    # Get the last second of audio
                    audio_segment = buffer[-self.sample_rate:]
                    
                    # Predict emotions
                    emotions = self._predict_emotions(audio_segment)
                    
                    # Add to history
                    with self.lock:
                        self.emotion_history.append(
                            EmotionDataPoint(
                                timestamp=datetime.now(),
                                emotions=emotions,
                                audio_data=audio_segment.copy()
                            )
                        )
                    
                    # Keep only the last 5 minutes of data (for memory efficiency)
                    if len(self.emotion_history) > 300:  # 300 samples = 5 minutes at 1 sample/second
                        with self.lock:
                            self.emotion_history = self.emotion_history[-300:]
                    
            except Exception as e:
                warnings.warn(f"Error in processing thread: {e}")
                time.sleep(0.1)
    
    def _predict_emotions(self, audio_data: np.ndarray) -> Dict[str, float]:
        """Predict emotions from audio data.
        
        Args:
            audio_data: Audio data as numpy array
            
        Returns:
            Dictionary of emotion probabilities
        """
        try:
            # Extract features (MFCC, Mel-spectrogram, etc.)
            mfccs = librosa.feature.mfcc(
                y=audio_data, 
                sr=self.sample_rate, 
                n_mfcc=40
            )
            
            # Reshape for the model (add batch and channel dimensions)
            mfccs = mfccs.T
            mfccs = np.expand_dims(mfccs, axis=0)
            mfccs = np.expand_dims(mfccs, axis=-1)
            
            # Predict emotions
            predictions = self.model.predict(mfccs, verbose=0)[0]
            
            # Map to emotion labels (adjust based on your model's output)
            emotion_labels = ['neutral', 'happy', 'sad', 'angry', 'fear', 'disgust', 'surprise']
            emotions = {label: float(prob) for label, prob in zip(emotion_labels, predictions)}
            
            return emotions
            
        except Exception as e:
            warnings.warn(f"Error in emotion prediction: {e}")
            return {}
    
    def get_emotion_history(self, time_window: int = 60) -> List[Dict]:
        """Get emotion history within the specified time window.
        
        Args:
            time_window: Time window in seconds
            
        Returns:
            List of emotion data points within the time window
        """
        now = datetime.now()
        with self.lock:
            return [
                {
                    'timestamp': point.timestamp,
                    'emotions': point.emotions,
                    'dominant_emotion': max(point.emotions.items(), key=lambda x: x[1])[0]
                }
                for point in self.emotion_history
                if (now - point.timestamp).total_seconds() <= time_window
            ]
    
    def get_emotion_stats(self, time_window: int = 60) -> Dict:
        """Get emotion statistics over the specified time window.
        
        Args:
            time_window: Time window in seconds
            
        Returns:
            Dictionary with emotion statistics
        """
        history = self.get_emotion_history(time_window)
        if not history:
            return {}
            
        # Calculate average emotion probabilities
        avg_emotions = {}
        for point in history:
            for emotion, prob in point['emotions'].items():
                if emotion not in avg_emotions:
                    avg_emotions[emotion] = []
                avg_emotions[emotion].append(prob)
        
        avg_emotions = {k: float(np.mean(v)) for k, v in avg_emotions.items()}
        
        # Get dominant emotion
        dominant_emotion = max(avg_emotions.items(), key=lambda x: x[1])[0]
        
        return {
            'avg_emotions': avg_emotions,
            'dominant_emotion': dominant_emotion,
            'total_samples': len(history),
            'time_window_seconds': time_window
        }

def test_audio_input():
    """Test function to check if microphone is working."""
    print("Testing microphone... Speak something...")
    
    def callback(indata, frames, time, status):
        if status:
            print(f"Status: {status}")
        if any(indata):
            volume_norm = np.linalg.norm(indata) * 10
            print(f"Volume: {'|' * int(volume_norm)}", end='\r')
    
    try:
        with sd.InputStream(callback=callback, channels=1, samplerate=SAMPLE_RATE):
            print("Press Ctrl+C to stop")
            while True:
                sd.sleep(1000)
    except KeyboardInterrupt:
        print("\nTest complete.")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    # Test the audio input
    test_audio_input()

    # In realtime_analyzer.py, add frame skipping for slower systems
def _process_audio(self):
    """Process audio data with frame skipping for performance"""
    buffer = np.array([], dtype=np.float32)
    process_every_n = 2  # Process every 2nd chunk for slower systems
    chunk_count = 0
    
    while self.is_recording or not self.audio_queue.empty():
        chunk_count += 1
        if chunk_count % process_every_n != 0:
            continue
        # Rest of processing logic...
