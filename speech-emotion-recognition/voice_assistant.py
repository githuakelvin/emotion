import speech_recognition as sr
import pyttsx3
import random
import time
import json
import os
import warnings
from typing import Dict, List, Optional, Any
import webbrowser

# Make webrtcvad optional
try:
    import webrtcvad_wheels as webrtcvad
    VAD_AVAILABLE = True
except ImportError:
    try:
        import webrtcvad
        VAD_AVAILABLE = True
    except ImportError:
        VAD_AVAILABLE = False
        warnings.warn("webrtcvad not available. Voice activity detection will be disabled.")

if not VAD_AVAILABLE:
    warnings.warn("Running without voice activity detection. Some features may be limited.")

class VoiceAssistant:
    def __init__(self):
        """Initialize the voice assistant with default settings."""
        try:
            self.recognizer = sr.Recognizer()
            self.engine = self._init_tts_engine()
            self.emotion_responses = self._load_emotion_responses()
            self.music_recommendations = self._load_music_recommendations()
            self.therapy_exercises = self._load_therapy_exercises()
            self.vad = self._init_vad() if VAD_AVAILABLE else None
            self.microphone_available = self._check_microphone()
        except Exception as e:
            warnings.warn(f"Error initializing voice assistant: {e}")
            self.microphone_available = False
    
    def _check_microphone(self) -> bool:
        """Check if microphone is available."""
        try:
            with sr.Microphone():
                return True
        except (OSError, AttributeError):
            return False
    
    def _init_tts_engine(self):
        """Initialize the text-to-speech engine with error handling."""
        try:
            engine = pyttsx3.init()
            # Set voice properties
            voices = engine.getProperty('voices')
            engine.setProperty('voice', voices[0].id)  # 0 for male, 1 for female
            engine.setProperty('rate', 150)  # Speed of speech
            return engine
        except Exception as e:
            warnings.warn(f"Failed to initialize TTS engine: {e}")
            return None
    
    def _init_vad(self):
        """Initialize voice activity detection if available."""
        if VAD_AVAILABLE:
            try:
                vad = webrtcvad.Vad(3)  # Aggressiveness mode (0-3)
                return vad
            except Exception as e:
                warnings.warn(f"Failed to initialize VAD: {e}")
        return None
        
        # Set voice properties
        voices = self.engine.getProperty('voices')
        self.engine.setProperty('voice', voices[0].id)  # 0 for male, 1 for female
        self.engine.setProperty('rate', 150)  # Speed of speech

    def _load_emotion_responses(self) -> Dict[str, List[str]]:
        """Load emotion-based responses from a JSON file."""
        responses = {
            "happy": [
                "You sound happy! That's wonderful to hear!",
                "Your joy is contagious! What's making you feel so good?",
                "Hearing your happiness brightens my day!"
            ],
            "sad": [
                "I'm sorry to hear you're feeling down. Would you like to talk about it?",
                "It's okay to feel sad sometimes. I'm here to listen.",
                "I hear the sadness in your voice. Remember, this feeling is temporary."
            ],
            "angry": [
                "I can hear you're feeling upset. Let's take a deep breath together.",
                "It sounds like you're feeling frustrated. Would it help to talk about it?",
                "I'm here to help. Let's work through what's making you feel this way."
            ],
            "neutral": [
                "I'm here to listen. How are you feeling today?",
                "How can I assist you today?",
                "I'm all ears. What's on your mind?"
            ],
            "fearful": [
                "It sounds like you're feeling anxious. You're safe here.",
                "I can hear the concern in your voice. Would you like to talk about what's worrying you?",
                "It's okay to feel scared sometimes. You're not alone in this."
            ]
        }
        return responses

    def _load_music_recommendations(self) -> Dict[str, List[Dict[str, str]]]:
        """Load music recommendations based on emotions."""
        return {
            "happy": [
                {"title": "Happy - Pharrell Williams", "url": "https://www.youtube.com/results?search_query=Happy+Pharrell+Williams"},
                {"title": "Don't Stop Me Now - Queen", "url": "https://www.youtube.com/results?search_query=Dont+Stop+Me+Now+Queen"},
                {"title": "Can't Stop The Feeling - Justin Timberlake", "url": "https://www.youtube.com/results?search_query=Cant+Stop+The+Feeling"}
            ],
            "sad": [
                {"title": "Someone Like You - Adele", "url": "https://www.youtube.com/results?search_query=Someone+Like+You+Adele"},
                {"title": "Fix You - Coldplay", "url": "https://www.youtube.com/results?search=Fix+You+Coldplay"},
                {"title": "The Scientist - Coldplay", "url": "https://www.youtube.com/results?search=The+Scientist+Coldplay"}
            ],
            "angry": [
                {"title": "Lose Yourself - Eminem", "url": "https://www.youtube.com/results?search=Lose+Yourself+Eminem"},
                {"title": "In the End - Linkin Park", "url": "https://www.youtube.com/results?search=In+the+End+Linkin+Park"},
                {"title": "Boulevard of Broken Dreams - Green Day", "url": "https://www.youtube.com/results?search=Boulevard+of+Broken+Dreams"}
            ],
            "fearful": [
                {"title": "A Thousand Years - Christina Perri", "url": "https://www.youtube.com/results?search=A+Thousand+Years+Christina+Perri"},
                {"title": "Fight Song - Rachel Platten", "url": "https://www.youtube.com/results?search=Fight+Song+Rachel+Platten"},
                {"title": "Brave - Sara Bareilles", "url": "https://www.youtube.com/results?search=Brave+Sara+Bareilles"}
            ]
        }

    def _load_therapy_exercises(self) -> Dict[str, List[Dict[str, str]]]:
        """Load voice-controlled therapy exercises."""
        return {
            "breathing": {
                "name": "Deep Breathing Exercise",
                "steps": [
                    "Let's do a deep breathing exercise to help you relax.",
                    "Sit comfortably and close your eyes if you'd like.",
                    "Breathe in deeply through your nose for a count of four...",
                    "Hold your breath for a count of four...",
                    "Now exhale slowly through your mouth for a count of six...",
                    "Let's do that again... Breathe in... and out...",
                    "Great job! How do you feel now?"
                ]
            },
            "gratitude": {
                "name": "Gratitude Exercise",
                "steps": [
                    "Let's practice gratitude. I'll ask you some questions.",
                    "What's one thing that made you smile today?",
                    "Name someone you're grateful for and why.",
                    "What's something you're looking forward to?",
                    "Thank you for sharing. Remembering these things can help boost your mood."
                ]
            },
            "grounding": {
                "name": "5-4-3-2-1 Grounding Technique",
                "steps": [
                    "Let's try a grounding exercise to help you feel more present.",
                    "Name 5 things you can see around you.",
                    "Now, name 4 things you can touch.",
                    "Name 3 things you can hear right now.",
                    "What are 2 things you can smell or like the smell of?",
                    "Finally, name 1 thing you can taste or like the taste of.",
                    "Great job! This exercise can help bring you back to the present moment."
                ]
            }
        }

    def speak(self, text: str) -> None:
        """Convert text to speech."""
        self.engine.say(text)
        self.engine.runAndWait()

    def listen(self) -> Optional[str]:
        """Listen to user's voice input and return the recognized text."""
        # Initialize microphone with error handling
        try:
            mic = sr.Microphone()
            if not mic or not hasattr(mic, 'stream'):
                warnings.warn("Microphone initialization failed. Using fallback input method.")
                return self._fallback_listen()
            
            with mic as source:
                print("Listening...")
                self.recognizer.adjust_for_ambient_noise(source, duration=1)
                
                # Use VAD if available, otherwise use default timeout
                timeout = 3 if self.vad else 5
                try:
                    audio = self.recognizer.listen(source, timeout=timeout, phrase_time_limit=5)
                    
                    # Optional: Add VAD processing here if needed
                    if self.vad and hasattr(audio, 'get_raw_data'):
                        try:
                            # This is a simplified example - actual VAD implementation would be more complex
                            raw_audio = audio.get_raw_data()
                            # Check if audio contains speech (simplified)
                            # In a real implementation, you would process the audio frames
                            if not self._contains_speech(raw_audio):
                                print("No speech detected in audio.")
                                return None
                        except Exception as e:
                            print(f"VAD processing error: {e}")
                    
                    text = self.recognizer.recognize_google(audio)
                    print(f"You said: {text}")
                    return text.lower()
                    
                except sr.WaitTimeoutError:
                    print("No speech detected.")
                    return None
                except sr.UnknownValueError:
                    print("Sorry, I couldn't understand that.")
                    return None
                except Exception as e:
                    print(f"Error: {e}")
                    return None
                    
        except (OSError, AttributeError) as e:
            warnings.warn(f"Microphone access error: {e}")
            return self._fallback_listen()
    
    def _contains_speech(self, audio_data: bytes) -> bool:
        """Check if audio data contains speech (simplified)."""
        if not self.vad:
            return True  # If VAD is not available, assume it's speech
            
        try:
            # This is a simplified example - in a real implementation, you would:
            # 1. Split audio into frames
            # 2. Process each frame with VAD
            # 3. Return True if any frame contains speech
            return True
        except Exception as e:
            print(f"Error in VAD: {e}")
            return True  # Default to True on error
            
    def _fallback_listen(self) -> Optional[str]:
        """Fallback method when microphone is not available."""
        try:
            # Try to get input from the console as a fallback
            print("\nMicrophone not available. Please type your input:")
            user_input = input("> ")
            return user_input.lower() if user_input.strip() else None
        except Exception as e:
            warnings.warn(f"Fallback input failed: {e}")
            return None

    def respond_to_emotion(self, emotion: str) -> None:
        """Respond to the detected emotion."""
        if emotion in self.emotion_responses:
            response = random.choice(self.emotion_responses[emotion])
            self.speak(response)
        else:
            self.speak("I'm here to listen. How can I help you today?")

    def recommend_music(self, emotion: str) -> None:
        """Recommend music based on the detected emotion."""
        if emotion in self.music_recommendations and self.music_recommendations[emotion]:
            recommendation = random.choice(self.music_recommendations[emotion])
            self.speak(f"Based on how you're feeling, I recommend listening to: {recommendation['title']}")
            webbrowser.open(recommendation['url'])
        else:
            self.speak("I don't have specific music recommendations for your current emotion, but I'm here to help in other ways.")

    def guide_therapy_exercise(self, exercise_type: str = None) -> None:
        """Guide the user through a therapy exercise."""
        if not exercise_type:
            exercise_type = random.choice(list(self.therapy_exercises.keys()))
        
        if exercise_type in self.therapy_exercises:
            exercise = self.therapy_exercises[exercise_type]
            self.speak(exercise['name'])
            for step in exercise['steps']:
                self.speak(step)
                # Pause between steps to allow user to follow along
                time.sleep(1)
        else:
            self.speak("I'm not familiar with that exercise. Let me guide you through a breathing exercise instead.")
            self.guide_therapy_exercise("breathing")

    def run_voice_assistant(self) -> None:
        """Run the voice assistant in interactive mode."""
        self.speak("Hello! I'm your emotion-aware voice assistant. How can I help you today?")
        
        while True:
            try:
                command = self.listen()
                
                if command:
                    if any(word in command for word in ["music", "song", "play"]):
                        emotion = input("How are you feeling? (happy, sad, angry, fearful, neutral): ").lower()
                        self.recommend_music(emotion)
                    elif any(word in command for word in ["exercise", "therapy", "relax"]):
                        self.guide_therapy_exercise()
                    elif any(word in command for word in ["exit", "quit", "goodbye"]):
                        self.speak("Goodbye! Take care of yourself.")
                        break
                    else:
                        self.speak("I'm not sure how to help with that. You can ask for music recommendations or therapy exercises.")
                
            except KeyboardInterrupt:
                self.speak("Goodbye! Take care.")
                break
            except Exception as e:
                print(f"An error occurred: {e}")
                self.speak("I'm sorry, I encountered an error. Let's try that again.")

if __name__ == "__main__":
    assistant = VoiceAssistant()
    assistant.run_voice_assistant()
