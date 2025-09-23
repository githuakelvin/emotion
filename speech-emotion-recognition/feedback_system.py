from typing import Dict, List
from datetime import datetime, timedelta

class PersonalizedFeedback:
    def __init__(self, user_id="default_user"):
        self.user_id = user_id
        self.feedback_history = []
        self.user_preferences = self._load_preferences()
    
    def _load_preferences(self) -> Dict:
        # Load user preferences from file or database
        return {
            'feedback_style': 'supportive',  # supportive, direct, clinical
            'sensitivity_level': 'medium',
            'preferred_exercises': ['breathing', 'grounding']
        }
    
    def generate_feedback(self, current_emotion: str, emotion_history: List) -> Dict:
        feedback = {
            'immediate_response': self._get_immediate_response(current_emotion),
            'suggested_actions': self._get_suggested_actions(current_emotion, emotion_history),
            'long_term_advice': self._get_long_term_advice(emotion_history)
        }
        
        self.feedback_history.append({
            'timestamp': datetime.now(),
            'emotion': current_emotion,
            'feedback_given': feedback
        })
        
        return feedback
    
    def _get_immediate_response(self, emotion: str) -> str:
        # Custom responses based on emotion and user preferences
        responses = {
            'happy': "It's great to see you're feeling positive!",
            'sad': "I notice you might be feeling down. Would you like to try a quick exercise?",
            'angry': "I sense some frustration. Let's take a moment to breathe together."
        }
        return responses.get(emotion, "I'm here to support you.")