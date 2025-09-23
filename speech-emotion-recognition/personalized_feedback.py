"""
Personalized Feedback Module

This module provides personalized feedback based on emotion analysis.
"""
from typing import Dict, List, Optional
import random

class PersonalizedFeedback:
    """Class to generate personalized feedback based on emotion analysis."""
    
    def __init__(self):
        """Initialize the feedback generator with default settings."""
        self.feedback_templates = {
            'happy': [
                "You sound really positive! Keep up the great energy!",
                "Your happiness is contagious! 😊",
                "Great to hear you're doing well!"
            ],
            'sad': [
                "I hear some sadness in your voice. It's okay to feel this way.",
                "I'm here to listen if you want to talk about what's on your mind.",
                "Remember that it's okay to not be okay. Take your time."
            ],
            'angry': [
                "I can hear the frustration. Let's take a deep breath together.",
                "It sounds like you're feeling upset. Would you like to talk about it?",
                "I'm here to help. Let's work through this together."
            ],
            'neutral': [
                "I'm here whenever you're ready to share more.",
                "How are you feeling today?",
                "I'm listening whenever you want to talk."
            ],
            'fear': [
                "It sounds like you might be feeling anxious. You're not alone in this.",
                "I hear some worry in your voice. Would it help to talk about it?",
                "It's okay to feel scared sometimes. I'm here to support you."
            ],
            'surprise': [
                "I can hear the surprise in your voice! Care to share what's on your mind?",
                "You sound surprised! Is everything okay?",
                "I wasn't expecting that reaction. What's going on?"
            ],
            'disgust': [
                "I sense some strong feelings there. Want to talk about what's bothering you?",
                "It sounds like something's really not sitting right with you.",
                "I hear the frustration. Let's work through this together."
            ]
        }
        
        self.encouragements = [
            "You're doing great!",
            "I believe in you!",
            "You've got this!",
            "One step at a time.",
            "Your feelings are valid.",
            "I'm here for you.",
            "You're stronger than you think.",
            "This feeling is temporary.",
            "You're not alone in this.",
            "I appreciate you sharing with me."
        ]
    
    def get_feedback(self, emotion: str, confidence: float = 1.0) -> str:
        """
        Get personalized feedback based on the detected emotion.
        
        Args:
            emotion: The detected emotion
            confidence: Confidence score of the emotion detection (0.0 to 1.0)
            
        Returns:
            A personalized feedback message
        """
        # Handle unknown or low confidence emotions
        if emotion not in self.feedback_templates or confidence < 0.3:
            return random.choice(self.encouragements)
            
        # Get a random template for the detected emotion
        templates = self.feedback_templates.get(emotion, self.feedback_templates['neutral'])
        feedback = random.choice(templates)
        
        # Add encouragement if confidence is high
        if confidence > 0.7:
            feedback += " " + random.choice(self.encouragements)
            
        return feedback
    
    def get_activity_suggestion(self, emotion: str) -> str:
        """
        Get a suggested activity based on the current emotion.
        
        Args:
            emotion: The current emotion
            
        Returns:
            A suggested activity
        """
        suggestions = {
            'happy': [
                "Keep doing what makes you happy!",
                "Share your joy with someone else today.",
                "Try something new while you're feeling good!"
            ],
            'sad': [
                "Consider going for a short walk outside.",
                "Try listening to your favorite music.",
                "Would you like to try some deep breathing exercises?"
            ],
            'angry': [
                "Try some deep breathing exercises.",
                "Going for a walk might help clear your mind.",
                "Would you like to try counting to ten slowly?"
            ],
            'neutral': [
                "Would you like to try a quick mindfulness exercise?",
                "How about trying something creative today?",
                "This might be a good time to check in with a friend."
            ],
            'fear': [
                "Let's try some grounding exercises together.",
                "Would you like to write down what's on your mind?",
                "Talking to someone you trust might help."
            ],
            'surprise': [
                "Would you like to explore what's causing this reaction?",
                "This might be a good time for some self-reflection.",
                "Talking about surprises can be helpful."
            ],
            'disgust': [
                "Sometimes writing down what's bothering us can help.",
                "Would you like to talk through what's on your mind?",
                "Taking a break might help put things in perspective."
            ]
        }
        
        return random.choice(suggestions.get(emotion, suggestions['neutral']))
