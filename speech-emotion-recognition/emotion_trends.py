"""
Emotion Trend Analyzer

This module provides functionality to analyze trends in emotion data over time.
"""
from typing import List, Dict, Any
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

class EmotionTrendAnalyzer:
    def __init__(self, window_size: int = 10):
        """
        Initialize the trend analyzer.
        
        Args:
            window_size: Number of recent emotions to consider for trend analysis
        """
        self.window_size = window_size
        self.emotion_history = []
        self.timestamps = []
        
    def add_emotion(self, emotion: str, timestamp: datetime = None):
        """
        Add a new emotion reading to the history.
        
        Args:
            emotion: Detected emotion (e.g., 'happy', 'sad')
            timestamp: When the emotion was detected (defaults to now)
        """
        if timestamp is None:
            timestamp = datetime.now()
            
        self.emotion_history.append(emotion)
        self.timestamps.append(timestamp)
        
        # Keep only the most recent readings
        if len(self.emotion_history) > self.window_size:
            self.emotion_history.pop(0)
            self.timestamps.pop(0)
    
    def get_trend(self) -> Dict[str, float]:
        """
        Calculate the current emotion trend.
        
        Returns:
            Dictionary with emotion probabilities
        """
        if not self.emotion_history:
            return {}
            
        # Simple frequency-based trend
        unique, counts = np.unique(self.emotion_history, return_counts=True)
        total = sum(counts)
        return {emotion: count/total for emotion, count in zip(unique, counts)}
    
    def get_trend_summary(self) -> str:
        """Get a human-readable summary of the current trend."""
        if not self.emotion_history:
            return "No emotion data available"
            
        trend = self.get_trend()
        if not trend:
            return "Insufficient data for trend analysis"
            
        dominant_emotion = max(trend.items(), key=lambda x: x[1])
        return f"Dominant emotion: {dominant_emotion[0]} ({dominant_emotion[1]:.1%})"
    
    def get_emotion_history(self, as_dataframe: bool = False):
        """
        Get the emotion history.
        
        Args:
            as_dataframe: If True, return as pandas DataFrame
            
        Returns:
            List of (timestamp, emotion) tuples or a DataFrame
        """
        if not as_dataframe:
            return list(zip(self.timestamps, self.emotion_history))
            
        return pd.DataFrame({
            'timestamp': self.timestamps,
            'emotion': self.emotion_history
        })
