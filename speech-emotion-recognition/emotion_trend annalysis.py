import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Any
import matplotlib.pyplot as plt

class EmotionTrendAnalyzer:
    def __init__(self, retention_days=30):
        self.emotion_history = []
        self.retention_days = retention_days
        
    def add_emotion_data(self, emotion_data: Dict, timestamp: datetime = None):
        if timestamp is None:
            timestamp = datetime.now()
        self.emotion_history.append((timestamp, emotion_data))
        self._clean_old_data()
    
    def _clean_old_data(self):
        # Keep only data from the retention period
        cutoff = datetime.now() - timedelta(days=self.retention_days)
        self.emotion_history = [
            (ts, data) for ts, data in self.emotion_history 
            if ts >= cutoff
        ]
    
    def get_daily_patterns(self) -> Dict:
        """Analyze emotion patterns by time of day"""
        if not self.emotion_history:
            return {}
            
        df = pd.DataFrame([
            {'timestamp': ts, 'emotion': data.get('dominant_emotion', 'unknown')}
            for ts, data in self.emotion_history
        ])
        
        df['hour'] = df['timestamp'].dt.hour
        hourly_patterns = df.groupby('hour')['emotion'].value_counts().unstack(fill_value=0)
        
        return {
            'hourly_patterns': hourly_patterns.to_dict(),
            'most_common_time': self._find_peak_emotion_times(hourly_patterns)
        }
    
    def detect_significant_changes(self) -> List[Dict]:
        """Flag significant emotion changes"""
        # Implementation for change detection
        pass
        
    def generate_trend_report(self) -> Dict:
        """Generate comprehensive trend report"""
        return {
            'daily_patterns': self.get_daily_patterns(),
            'significant_changes': self.detect_significant_changes(),
            'summary_statistics': self._calculate_summary_stats()
        }

# Then in app.py, add:
# from emotion_trends import EmotionTrendAnalyzer
# if 'trend_analyzer' not in st.session_state:
#     st.session_state.trend_analyzer = EmotionTrendAnalyzer()