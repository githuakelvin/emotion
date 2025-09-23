import streamlit as st
import numpy as np
import os
import sys
import tempfile
import time
from datetime import datetime
import pandas as pd
import plotly.express as px
from models import load_models, predict_emotion, get_models_status, model_manager
from emotion_trends import EmotionTrendAnalyzer
from personalized_feedback import PersonalizedFeedback
from privacy_manager import PrivacyManager
import warnings
import importlib
from typing import Optional, Dict, Any

# Suppress warnings
warnings.filterwarnings('ignore')

# Add the current directory to the path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Try to import optional dependencies with fallbacks
try:
    import tensorflow as tf
    from tensorflow import keras
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    st.warning("TensorFlow is not available. Some features may be limited.")

try:
    import joblib
    JOBLIB_AVAILABLE = True
except ImportError:
    JOBLIB_AVAILABLE = False
    st.warning("Joblib is not available. Model loading/saving will be disabled.")

# Import optional components with fallbacks
def safe_import(module_name: str, class_name: str = None, default=None):
    """Safely import a module or class with a fallback."""
    try:
        module = importlib.import_module(module_name)
        return getattr(module, class_name) if class_name else module
    except (ImportError, AttributeError) as e:
        st.warning(f"Warning: {module_name}{'.' + class_name if class_name else ''} not available: {str(e)}")
        return default

# Import optional components with fallbacks
EmotionTrendAnalyzer = safe_import('emotion_trends', 'EmotionTrendAnalyzer', None)
PersonalizedFeedback = safe_import('personalized_feedback', 'PersonalizedFeedback', None)
PrivacyManager = safe_import('privacy_manager', 'PrivacyManager', None)
handle_analysis_errors = safe_import('error_handler', 'handle_analysis_errors', lambda f: f)

# Import multi-modal analysis components
try:
    from multimodal_analyzer import MultiModalEmotionAnalyzer, ModalityType
    from multimodal_ui import MultiModalUI
    MULTI_MODAL_AVAILABLE = True
except ImportError as e:
    st.warning(f"Multi-modal analysis components not available: {str(e)}")
    MultiModalEmotionAnalyzer = None
    MultiModalUI = None
    MULTI_MODAL_AVAILABLE = False

# Initialize session state with error handling
def initialize_session_state():
    """Initialize session state with proper error handling."""
    if 'initialized' not in st.session_state:
        st.session_state.initialized = True
        
        # Initialize components with error handling
        try:
            st.session_state.trend_analyzer = EmotionTrendAnalyzer() if EmotionTrendAnalyzer else None
            st.session_state.feedback_system = PersonalizedFeedback() if PersonalizedFeedback else None
            st.session_state.privacy_manager = PrivacyManager() if PrivacyManager else None
            
            # Initialize models and other resources
            st.session_state.models_loaded = False
            
        except Exception as e:
            st.error(f"Failed to initialize session state: {str(e)}")
            st.session_state.initialization_error = str(e)

# Initialize session state
initialize_session_state()

# Initialize model components
model = None
scaler = None
label_encoder = None

# Check if TensorFlow and joblib are available
TENSORFLOW_AVAILABLE = True
try:
    import tensorflow as tf
except ImportError:
    TENSORFLOW_AVAILABLE = False
    st.error("TensorFlow is not installed. Some features may be limited.")

JOBLIB_AVAILABLE = True
try:
    import joblib
except ImportError:
    JOBLIB_AVAILABLE = False
    st.error("joblib is not installed. Model loading will fail.")

# Load ML models with error handling
def load_models():
    """Load ML models with proper error handling."""
    global model, scaler, label_encoder
    
    if not TENSORFLOW_AVAILABLE or not JOBLIB_AVAILABLE:
        st.error("Missing required dependencies. Please install TensorFlow and joblib.")
        return False
    
    try:
        # Load models using the model_manager
        if model_manager.load_models():
            model = model_manager.model
            scaler = model_manager.scaler
            label_encoder = model_manager.label_encoder
            st.session_state.models_loaded = True
            return True
        return False
    except Exception as e:
        st.error(f"Failed to load models: {str(e)}")
        st.session_state.models_loaded = False
        return False

# Load models on startup
if 'models_loaded' not in st.session_state:
    st.session_state.models_loaded = False

if not st.session_state.models_loaded:
    load_models()

# Use the error handler decorator for data processing
@handle_analysis_errors
def process_emotion_data(audio_path):
    """Process audio data and return emotion predictions with error handling."""
    if not st.session_state.models_loaded:
        raise RuntimeError("Models not loaded. Please check the logs for errors.")
    
    # Your existing processing code
    return predict_emotion_from_audio(audio_path, model, scaler, label_encoder)

# Import local modules with error handling
try:
    from utils import (
        extract_features, 
        predict_emotion_from_audio, 
        create_audio_visualization, 
        analyze_emotion_pattern, 
        analyze_audio_characteristics
    )
    UTILS_AVAILABLE = True
except ImportError as e:
    st.warning(f"Warning: Some utility functions are not available: {str(e)}")
    UTILS_AVAILABLE = False

# Import voice assistant with error handling
try:
    from voice_assistant import VoiceAssistant
    VOICE_ASSISTANT_AVAILABLE = True
except ImportError as e:
    st.warning(f"Warning: Voice assistant is not available: {str(e)}")
    VOICE_ASSISTANT_AVAILABLE = False

# Try to import real-time analysis modules
REAL_TIME_AVAILABLE = False
if UTILS_AVAILABLE and TENSORFLOW_AVAILABLE:
    try:
        from realtime_analyzer import RealTimeAnalyzer
        from realtime_dashboard import RealTimeDashboard
        REAL_TIME_AVAILABLE = True
    except ImportError as e:
        st.warning(f"Real-time analysis is not available: {str(e)}")
        REAL_TIME_AVAILABLE = False

def check_dependencies():
    """Check for required dependencies and return a list of missing ones."""
    missing = []
    required = {
        'tensorflow': 'tensorflow',
        'numpy': 'numpy',
        'pandas': 'pandas',
        'librosa': 'librosa',
        'sounddevice': 'sounddevice',
        'deepface': 'deepface',
        'opencv-python': 'cv2',
        'streamlit': 'streamlit',
        'plotly': 'plotly',
        'pyaudio': 'pyaudio',
        'soundfile': 'soundfile',
        'webrtcvad': 'webrtcvad',
        'nltk': 'nltk',
        'spacy': 'spacy',
        'textblob': 'textblob',
        'vaderSentiment': 'vaderSentiment',
        'joblib': 'joblib',
        'matplotlib': 'matplotlib',
        'seaborn': 'seaborn'
    }
    
    for pkg_name, import_name in required.items():
        try:
            __import__(import_name)
        except ImportError:
            missing.append(f"{pkg_name} (required for {get_feature_name(pkg_name)})")
    
    # Additional checks for optional dependencies
    try:
        import tensorflow as tf
        if not hasattr(tf, 'keras'):
            missing.append("tf-keras (required for TensorFlow Keras integration)")
    except ImportError:
        pass  # Already handled in required dependencies
    
    return missing

def get_feature_name(pkg_name):
    """Map package names to feature names for better error messages."""
    feature_map = {
        'tensorflow': 'deep learning models',
        'numpy': 'numerical operations',
        'pandas': 'data processing',
        'librosa': 'audio processing',
        'sounddevice': 'audio I/O',
        'deepface': 'facial analysis',
        'opencv-python': 'computer vision',
        'streamlit': 'web interface',
        'plotly': 'interactive visualizations',
        'pyaudio': 'real-time audio',
        'soundfile': 'audio file I/O',
        'webrtcvad': 'voice activity detection',
        'nltk': 'natural language processing',
        'spacy': 'advanced NLP',
        'textblob': 'text processing',
        'vaderSentiment': 'sentiment analysis',
        'joblib': 'model persistence',
        'matplotlib': 'plotting',
        'seaborn': 'statistical visualizations'
    }
    return feature_map.get(pkg_name, 'various features')
    
    if missing:
        st.warning(f"Some features disabled due to missing dependencies: {', '.join(missing)}")
        return False
    return True

# Call this function early in your app
dependencies_available = check_dependencies()

from config import Config
from key_manager import key_manager

# Validate configuration on startup
try:
    Config.validate()
except ValueError as e:
    st.error(f"Configuration error: {e}. Please check your environment variables.")
    st.stop()

# Example of using wearable integration
if st.sidebar.checkbox("Enable Wearable Integration"):
    from wearable_integration import WearableIntegration
    wearable = WearableIntegration()
    
    if st.button("Connect to Fitbit"):
        if wearable.authenticate_fitbit():
            st.success("Connected to Fitbit!")
            heart_data = wearable.get_heart_rate_data()
            if heart_data:
                st.write("Heart rate data:", heart_data)

# Initialize session state
if 'initialized' not in st.session_state:
    st.session_state.initialized = True
    st.session_state.trend_analyzer = EmotionTrendAnalyzer()
    st.session_state.feedback_system = PersonalizedFeedback()
    st.session_state.privacy_manager = PrivacyManager()

# Set page config
st.set_page_config(
    page_title="🎤 Speech Emotion Recognition",
    page_icon="🎤",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
<style>
    .main {
        max-width: 1200px;
        padding: 2rem;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        border-radius: 5px;
        padding: 0.5rem 1rem;
        border: none;
        font-weight: bold;
    }
    .stButton>button:hover {
        background-color: #45a049;
    }
    .stFileUploader>div>div>div>button {
        background-color: #2196F3;
        color: white;
    }
    .stProgress>div>div>div>div {
        background-color: #4CAF50;
    }
</style>
""", unsafe_allow_html=True)

# Load models
model_loaded = load_models()
model_status = get_models_status()

# App header
st.title("🎤 Speech Emotion Recognition")
st.markdown("---")

# Show model status (hidden by default, only show if there's an error)
if not model_loaded:
    with st.expander("⚠️ Model Status", expanded=False):
        st.error("❌ Failed to load models. Please check the model files.")
        st.warning("""
        Please make sure you have the following files in the 'model' folder:
        - speech_emotion_model.h5
        - label_encoder.joblib
        - scaler.joblib
        
        You can train the model using the training script if you haven't already.
        """)

# App title and description
st.title("🎤 Speech Emotion Recognition & Voice Assistant")
st.markdown("""
This app analyzes speech patterns to recognize emotions and provides an interactive voice assistant
that responds to emotions, recommends music, and guides therapy exercises.

**Features:**
- 📊 **Real-time Emotion Analysis**: Live microphone input with instant emotion detection
- 🎙️ **Voice Assistant**: Interactive voice-based assistance with emotion responses
- 🎵 **Music Recommendations**: Get song suggestions based on your mood
- 🧘 **Therapy Exercises**: Guided exercises for emotional well-being

**Note:** This is a demonstration tool and should not be used for clinical diagnosis.
""")
# Add to your tab names
tab_names = ["🎤 Emotion Detection", "📊 Trends & Insights", "🎙️ Voice Assistant"]

# In your tab setup
tab1, tab2, tab3 = st.tabs(tab_names)

# In the trends tab
with tab2:
    st.header("Emotion Trends & Insights")
    
    if st.button("Generate Trend Report"):
        report = st.session_state.trend_analyzer.generate_trend_report()
        
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Daily Patterns")
            st.write(report['daily_patterns'])
        
        with col2:
            st.subheader("Weekly Summary")
            st.plotly_chart(create_trend_chart(report))
# Model components are already loaded at the top of the file
# Check if models loaded successfully
if not st.session_state.get('models_loaded', False):
    st.warning("Please make sure you have trained the model and placed the model files in the 'model' folder.")
    st.info("""
    To train the model, run the training script first. The model folder should contain:
    - speech_emotion_model.h5
    - label_encoder.joblib
    - scaler.joblib
    """)
# Initialize multi-modal analysis if available
if MULTI_MODAL_AVAILABLE and 'multimodal_analyzer' not in st.session_state:
    try:
        st.session_state.multimodal_analyzer = MultiModalEmotionAnalyzer(
            use_face=True, 
            use_speech=True, 
            use_text=True, 
            use_physio=False  # Disable physiological analysis by default as it requires special hardware
        )
        st.session_state.multimodal_analyzer.start()
    except Exception as e:
        st.warning(f"Failed to initialize MultiModalEmotionAnalyzer: {str(e)}")
        st.session_state.multimodal_analyzer = None

# Create tabs for different functionalities
tab_names = ["🎤 Emotion Detection", "🎙️ Voice Assistant"]
if REAL_TIME_AVAILABLE:
    tab_names.insert(1, "📊 Real-time Analysis")

# Add Multi-modal tab if available
if MULTI_MODAL_AVAILABLE:
    tab_names.append("🔄 Multi-modal Analysis")

tabs = st.tabs(tab_names)

# Assign tabs to variables
tab1 = tabs[0]
tab2 = tabs[2] if REAL_TIME_AVAILABLE else tabs[1]

# Multi-modal tab content
if MULTI_MODAL_AVAILABLE:
    with tabs[-1]:  # Last tab is multi-modal
        if hasattr(st.session_state, 'multimodal_analyzer') and st.session_state.multimodal_analyzer is not None:
            try:
                multimodal_ui = MultiModalUI(st.session_state.multimodal_analyzer)
                multimodal_ui.update_ui()
            except Exception as e:
                st.error(f"Error in multi-modal analysis: {str(e)}")
                st.warning("Please check that all required dependencies are installed and try again.")
        else:
            st.warning("""
            Multi-modal analysis is not available. This could be due to:
            - Missing dependencies (install with `pip install -r requirements_multi_modal.txt`)
            - Missing hardware (e.g., camera for facial analysis)
            - Missing model files
            
            Check the terminal for more detailed error messages.
            """)
    # Add real-time analysis tab if available
    if REAL_TIME_AVAILABLE:
        tab_realtime = tabs[1]

    # Sidebar
    st.sidebar.header("About")
    st.sidebar.info("""
    This application uses deep learning to analyze speech patterns and recognize emotions.
    The model is based on LSTM architecture and trained on the CREMA-D dataset.
    """)
    
    st.sidebar.header("Instructions")
    st.sidebar.write("""
    1. Upload an audio file (WAV format recommended) or use the voice assistant
    2. The app will analyze the audio and extract features
    3. View the emotion prediction and visualization
    4. Interact with the voice assistant for music recommendations or therapy exercises
    """)
    
    # Initialize voice assistant
    if 'assistant' not in st.session_state:
        st.session_state.assistant = VoiceAssistant()
    
    # Voice assistant controls
    st.sidebar.header("Voice Assistant")
    
    if st.sidebar.button("🎙️ Start Voice Assistant"):
        with st.sidebar.expander("Voice Assistant Console", expanded=True):
            st.info("Listening... (Speak now)")
            user_input = st.session_state.assistant.listen()
            if user_input:
                st.write(f"You: {user_input}")
                
                # Process commands
                if any(word in user_input for word in ["music", "song", "play"]):
                    emotion = st.text_input("How are you feeling? (happy, sad, angry, fearful, neutral):").lower()
                    if emotion:
                        st.session_state.assistant.recommend_music(emotion)
                elif any(word in user_input for word in ["exercise", "therapy", "relax"]):
                    st.session_state.assistant.guide_therapy_exercise()
                else:
                    st.session_state.assistant.speak("I can help with music recommendations or guide you through therapy exercises. Just ask!")
    
    # Quick action buttons
    st.sidebar.markdown("### Quick Actions")
    col1, col2 = st.sidebar.columns(2)
    
    with col1:
        if st.button("🎵 Music Recommendations"):
            emotion = st.session_state.get('current_emotion', 'neutral')
            st.session_state.assistant.recommend_music(emotion)
    
    with col2:
        if st.button("🧘 Therapy Exercise"):
            st.session_state.assistant.guide_therapy_exercise()
    
    # File upload
    uploaded_file = st.file_uploader("Upload an audio file", type=["wav", "mp3"])

    if uploaded_file is not None:
        # Save uploaded file to temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = tmp_file.name
        
        # Display audio player
        st.audio(uploaded_file, format='audio/wav')
        
        # Create visualization
        st.subheader("Audio Analysis")
        fig = create_audio_visualization(tmp_path)
        st.pyplot(fig)
        
        # Predict emotion
        st.subheader("Emotion Prediction")
        with st.spinner("Analyzing speech patterns..."):
            emotion, confidence, prediction = predict_emotion_from_audio(
                tmp_path, model, scaler, label_encoder
            )
        
        if emotion.startswith("Error"):
            st.error(emotion)
        else:
            # Store current emotion in session state for voice assistant
            st.session_state['current_emotion'] = emotion
            
            # Store in trend analyzer if available
            if hasattr(st.session_state, 'trend_analyzer'):
                st.session_state.trend_analyzer.add_emotion_data({
                    'emotion': emotion,
                    'confidence': confidence,
                    'timestamp': datetime.now()
                })
            
            # Generate feedback if available
            feedback = None
            if hasattr(st.session_state, 'feedback_system') and hasattr(st.session_state, 'trend_analyzer'):
                feedback = st.session_state.feedback_system.generate_feedback(
                    emotion, 
                    st.session_state.trend_analyzer.emotion_history
                )
            
            # Display results
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric("Predicted Emotion", emotion)
                st.metric("Confidence", f"{confidence*100:.2f}%")
                
                # Display feedback if available
                if feedback:
                    st.subheader("Personalized Feedback")
                    st.write(feedback)
                
                # Emotion-based response
                if st.button("💬 Get Response to Emotion"):
                    with st.spinner("Generating response..."):
                        if hasattr(st.session_state, 'assistant'):
                            st.session_state.assistant.respond_to_emotion(emotion)
            
            with col2:
                # Emotion probabilities chart
                emotions = label_encoder.classes_
                probs = prediction[0]
                prob_df = pd.DataFrame({
                    'Emotion': emotions,
                    'Probability': probs
                }).sort_values('Probability', ascending=False)
                
                st.bar_chart(prob_df.set_index('Emotion'))
            
            # Add some spacing
            st.write("")
            
            # Show detailed analysis
            st.subheader("📊 Detailed Emotion Analysis")
            with st.spinner("Generating in-depth analysis..."):
                analysis = analyze_emotion_pattern(prediction, label_encoder, tmp_path)
                
                # Display primary emotion and confidence
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Primary Emotion", analysis['primary_emotion'].capitalize())
                with col2:
                    st.metric("Confidence Level", f"{analysis['primary_confidence']*100:.1f}%")
                
                # Display emotion description and context
                st.markdown("### Emotion Interpretation")
                st.info(analysis['description'])
                st.write(analysis['context'])
                
                # Display secondary emotions if available
                if any(analysis['secondary_emotions']):
                    st.markdown("### Other Detected Emotions")
                    for emotion in analysis['secondary_emotions']:
                        if emotion and emotion['emotion']:
                            st.write(f"- {emotion['emotion'].capitalize()} ({emotion['probability']*100:.1f}%)")
                
                # Display audio characteristics
                if 'audio_characteristics' in analysis:
                    st.markdown("### 🎙️ Audio Characteristics")
                    st.markdown(analysis['audio_characteristics'])
                
                # Add some health-related information (for educational purposes only)
                if analysis['primary_emotion'] in ['sad', 'angry', 'fearful']:
                    st.warning("""
                    **Note on Emotional Well-being**
                    
                    This analysis suggests the presence of challenging emotions. Remember:
                    - It's completely normal to experience these feelings
                    - Acknowledging emotions is an important step in emotional well-being
                    - If these feelings persist or feel overwhelming, consider reaching out to a 
                      mental health professional for support
                    - You're not alone, and help is available
                    """)
            
        # Clean up temporary file
        try:
            os.unlink(tmp_path)
        except Exception as e:
            print(f"Error removing temporary file: {e}")
    
    else:
        # Demo section
        st.info("""
        👆 Upload an audio file to get started. 
        For best results, use clear speech recordings in WAV format.
        
        If you don't have a file ready, you can use one of these sample actions:
        """)
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("Show Model Information"):
                st.subheader("Model Architecture")
                st.text("LSTM-based neural network for sequence classification")
                st.write("**Input:** Audio features (MFCC, Chroma, Mel-spectrogram)")
                st.write("**Output:** Emotion classification")
                st.write("**Classes:**", ", ".join(label_encoder.classes_))
        
        with col2:
            if st.button("Show Feature Details"):
                st.subheader("Extracted Audio Features")
                st.write("""
                - **MFCC (Mel-Frequency Cepstral Coefficients):** 40 coefficients
                - **Chroma:** 12 pitch classes
                - **Mel-spectrogram:** 128 bands
                """)
                st.write("Total features: 180 per audio sample")
        
        with col3:
            if st.button("Show Mental Health Context"):
                st.subheader("About Mental Health Detection")
                st.write("""
                Research suggests that speech patterns can indicate mental health conditions:
                - Depression: Slower speech, reduced pitch variability
                - Anxiety: Faster speech, higher pitch
                - Other conditions may affect speech rhythm and prosody
                
                This demo shows how ML might detect these patterns, but clinical validation is essential.
                """)

# Footer
st.markdown("---")
st.markdown("""
**Speech Emotion Recognition for Mental Health Detection** | 
""")
#[GitHub Repository](https://github.com/yourusername/speech-emotion-recognition)
