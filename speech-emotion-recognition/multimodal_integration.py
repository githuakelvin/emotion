import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from datetime import datetime
import time
import threading
import queue
from enum import Enum
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import joblib
from tensorflow.keras.models import load_model
import os

# Import utility functions for audio analysis
from utils import predict_emotion_from_audio, analyze_emotion_pattern, create_audio_visualization

# Import the analysis modules
from facial_analysis import FaceAnalyzer, FacialExpression
from text_sentiment import TextSentimentAnalyzer, SentimentAnalysis
from physiological_analysis import HeartRateMonitor, PhysiologicalData

class ModalityType(Enum):
    """Enum for different types of modalities."""
    FACIAL = "facial"
    SPEECH = "speech"
    TEXT = "text"
    PHYSIOLOGICAL = "physiological"

@dataclass
class EmotionScores:
    """Data class to store emotion scores from different modalities."""
    timestamp: datetime
    modality: ModalityType
    scores: Dict[str, float]  # Emotion -> score
    confidence: float  # 0.0 to 1.0
    raw_data: Any  # Raw data from the modality

class EmotionType(Enum):
    """Standardized emotion types across modalities."""
    HAPPY = "happy"
    SAD = "sad"
    ANGRY = "angry"
    FEAR = "fear"
    SURPRISE = "surprise"
    DISGUST = "disgust"
    NEUTRAL = "neutral"

class MultiModalEmotionAnalyzer:
    """Class for integrating and fusing data from multiple modalities."""
    
    def __init__(self, 
                 use_face: bool = True,
                 use_speech: bool = True,
                 use_text: bool = True,
                 use_physio: bool = True):
        """Initialize the multi-modal emotion analyzer.
        
        Args:
            use_face: Whether to use facial expression analysis
            use_speech: Whether to use speech emotion analysis
            use_text: Whether to use text sentiment analysis
            use_physio: Whether to use physiological data analysis
        """
        self.use_face = use_face
        self.use_speech = use_speech
        self.use_text = use_text
        self.use_physio = use_physio
        
        # Initialize analyzers
        self.face_analyzer = FaceAnalyzer() if use_face else None
        self.text_analyzer = TextSentimentAnalyzer() if use_text else None
        self.physio_monitor = HeartRateMonitor(mode='simulate') if use_physio else None
        
        # For speech, we'll use the existing voice assistant's functionality
        
        # Data queues for each modality
        self.face_queue = queue.Queue()
        self.speech_queue = queue.Queue()
        self.text_queue = queue.Queue()
        self.physio_queue = queue.Queue()
        
        # Fused results
        self.fused_emotions = {}
        self.emotion_history = []
        self.max_history = 1000  # Maximum number of entries to keep in history
        
        # Thread control
        self.is_running = False
        self.fusion_thread = None
        
        # Weights for each modality (can be adjusted based on confidence)
        self.modality_weights = {
            ModalityType.FACIAL: 0.4,
            ModalityType.SPEECH: 0.3,
            ModalityType.TEXT: 0.2,
            ModalityType.PHYSIOLOGICAL: 0.1
        }
    
    def start(self):
        """Start all analyzers and the fusion thread."""
        if self.is_running:
            return
            
        self.is_running = True
        
        # Start individual analyzers
        if self.face_analyzer:
            self.face_analyzer.start_analysis()
            
        if self.physio_monitor:
            self.physio_monitor.start_monitoring()
        
        # Start the fusion thread
        self.fusion_thread = threading.Thread(target=self._fusion_loop)
        self.fusion_thread.daemon = True
        self.fusion_thread.start()
    
    def stop(self):
        """Stop all analyzers and the fusion thread."""
        self.is_running = False
        
        # Stop individual analyzers
        if self.face_analyzer:
            self.face_analyzer.stop_analysis()
            
        if self.physio_monitor:
            self.physio_monitor.stop_monitoring()
        
        # Wait for the fusion thread to finish
        if self.fusion_thread and self.fusion_thread.is_alive():
            self.fusion_thread.join(timeout=1.0)
    
    def add_facial_data(self, expression: FacialExpression):
        """Add facial expression data to the queue."""
        if not self.use_face:
            return
            
        # Convert to standard emotion scores
        scores = {
            'happy': expression.emotions.get('happy', 0) / 100.0,  # Convert from percentage
            'sad': expression.emotions.get('sad', 0) / 100.0,
            'angry': expression.emotions.get('angry', 0) / 100.0,
            'fear': expression.emotions.get('fear', 0) / 100.0,
            'surprise': expression.emotions.get('surprise', 0) / 100.0,
            'disgust': expression.emotions.get('disgust', 0) / 100.0,
            'neutral': expression.emotions.get('neutral', 0) / 100.0
        }
        
        # Calculate confidence (entropy-based)
        entropy = -sum(p * np.log2(p + 1e-10) for p in scores.values() if p > 0)
        max_entropy = np.log2(len(scores))
        confidence = 1.0 - (entropy / max_entropy)
        
        # Add to queue
        emotion_scores = EmotionScores(
            timestamp=datetime.now(),
            modality=ModalityType.FACIAL,
            scores=scores,
            confidence=confidence,
            raw_data=expression
        )
        
        self.face_queue.put(emotion_scores)
    
    def add_speech_data(self, emotion_scores: Dict[str, float], audio_data: Any = None):
        """Add speech emotion data to the queue."""
        if not self.use_speech:
            return
            
        # Ensure all emotion types are present
        for emotion in EmotionType:
            if emotion.value not in emotion_scores:
                emotion_scores[emotion.value] = 0.0
        
        # Calculate confidence (based on the maximum probability)
        max_prob = max(emotion_scores.values())
        confidence = max_prob  # Simple confidence based on max probability
        
        # Add to queue
        emotion_data = EmotionScores(
            timestamp=datetime.now(),
            modality=ModalityType.SPEECH,
            scores=emotion_scores,
            confidence=confidence,
            raw_data=audio_data
        )
        
        self.speech_queue.put(emotion_data)
    
    def add_text_data(self, text: str):
        """Add text data for sentiment and emotion analysis."""
        if not self.use_text or not text.strip():
            return
            
        # Analyze the text
        analysis = self.text_analyzer.analyze_text(text)
        
        # Convert to standard emotion scores
        scores = {
            'happy': analysis.emotion_scores.get('happy', 0),
            'sad': analysis.emotion_scores.get('sad', 0),
            'angry': analysis.emotion_scores.get('angry', 0),
            'fear': analysis.emotion_scores.get('fear', 0),
            'surprise': analysis.emotion_scores.get('surprise', 0),
            'disgust': analysis.emotion_scores.get('disgust', 0),
            'neutral': analysis.emotion_scores.get('neutral', 0)
        }
        
        # Use the polarity as confidence (absolute value)
        confidence = abs(analysis.polarity)
        
        # Add to queue
        emotion_data = EmotionScores(
            timestamp=datetime.now(),
            modality=ModalityType.TEXT,
            scores=scores,
            confidence=confidence,
            raw_data=text
        )
        
        self.text_queue.put(emotion_data)
    
    def add_physiological_data(self, physio_data: PhysiologicalData):
        """Add physiological data to the queue."""
        if not self.use_physio:
            return
            
        # Map physiological signals to emotions (simplified)
        # In a real system, this would be more sophisticated
        heart_rate = physio_data.heart_rate
        hrv = physio_data.hrv or 50.0  # Default if None
        
        # Calculate emotion scores based on physiological signals
        # These are heuristic mappings and should be calibrated with real data
        scores = {
            'happy': self._map_hrv_to_emotion(hrv, 'happy'),
            'sad': self._map_hrv_to_emotion(hrv, 'sad'),
            'angry': self._map_hr_to_emotion(heart_rate, 'angry'),
            'fear': self._map_hr_to_emotion(heart_rate, 'fear'),
            'surprise': 0.3,  # Hard to detect from physiology alone
            'disgust': 0.2,   # Hard to detect from physiology alone
            'neutral': 0.5    # Default neutral
        }
        
        # Normalize scores
        total = sum(scores.values())
        if total > 0:
            scores = {k: v / total for k, v in scores.items()}
        
        # Calculate confidence based on signal quality
        confidence = 0.7  # Placeholder
        
        # Add to queue
        emotion_data = EmotionScores(
            timestamp=datetime.now(),
            modality=ModalityType.PHYSIOLOGICAL,
            scores=scores,
            confidence=confidence,
            raw_data=physio_data
        )
        
        self.physio_queue.put(emotion_data)
    
    def _map_hrv_to_emotion(self, hrv: float, emotion: str) -> float:
        """Map HRV to emotion score."""
        # These are simplified mappings and should be calibrated with real data
        if emotion == 'happy':
            # Higher HRV is associated with positive emotions
            return min(1.0, hrv / 100.0)
        elif emotion == 'sad':
            # Lower HRV is associated with negative emotions like sadness
            return max(0.0, 1.0 - (hrv / 100.0))
        else:
            return 0.0
    
    def _map_hr_to_emotion(self, heart_rate: float, emotion: str) -> float:
        """Map heart rate to emotion score."""
        # These are simplified mappings and should be calibrated with real data
        if emotion == 'angry':
            # High heart rate can indicate anger
            return min(1.0, max(0.0, (heart_rate - 70) / 30.0))
        elif emotion == 'fear':
            # High heart rate can also indicate fear
            return min(1.0, max(0.0, (heart_rate - 80) / 40.0))
        else:
            return 0.0
    
    def _fusion_loop(self):
        """Main loop for fusing data from different modalities."""
        while self.is_running:
            try:
                # Process data from each modality
                self._process_modality(self.face_queue, ModalityType.FACIAL)
                self._process_modality(self.speech_queue, ModalityType.SPEECH)
                self._process_modality(self.text_queue, ModalityType.TEXT)
                self._process_modality(self.physio_queue, ModalityType.PHYSIOLOGICAL)
                
                # Fuse the results
                self._fuse_modalities()
                
                # Sleep to prevent high CPU usage
                time.sleep(0.1)
                
            except Exception as e:
                print(f"Error in fusion loop: {e}")
                time.sleep(1.0)
    
    def _process_modality(self, data_queue: queue.Queue, modality: ModalityType):
        """Process data from a single modality."""
        try:
            # Get the latest data point (non-blocking)
            while not data_queue.empty():
                data = data_queue.get_nowait()
                
                # Store the latest data point for this modality
                self.fused_emotions[modality] = data
                
                # Add to history
                self.emotion_history.append(data)
                
                # Limit history size
                if len(self.emotion_history) > self.max_history:
                    self.emotion_history = self.emotion_history[-self.max_history:]
                    
        except queue.Empty:
            pass
        except Exception as e:
            print(f"Error processing {modality.value} data: {e}")
    
    def _fuse_modalities(self):
        """Fuse data from all available modalities."""
        if not self.fused_emotions:
            return
            
        # Initialize combined scores
        combined_scores = {emotion.value: 0.0 for emotion in EmotionType}
        total_weight = 0.0
        
        # Combine scores from each modality
        for modality, data in self.fused_emotions.items():
            weight = self.modality_weights.get(modality, 0.0) * data.confidence
            
            for emotion, score in data.scores.items():
                if emotion in combined_scores:
                    combined_scores[emotion] += score * weight
            
            total_weight += weight
        
        # Normalize the scores
        if total_weight > 0:
            combined_scores = {k: v / total_weight for k, v in combined_scores.items()}
        
        # Store the fused result
        self.fused_result = {
            'timestamp': datetime.now(),
            'scores': combined_scores,
            'dominant_emotion': max(combined_scores.items(), key=lambda x: x[1])[0],
            'confidence': max(combined_scores.values()) if combined_scores else 0.0
        }
    
    def get_fused_emotion(self) -> Dict:
        """Get the current fused emotion result."""
        return self.fused_result if hasattr(self, 'fused_result') else None
    
    def get_emotion_history(self, time_window: float = 60.0) -> List[Dict]:
        """Get emotion history within the specified time window."""
        now = datetime.now()
        
        # Filter by time window
        history = [
            {
                'timestamp': data.timestamp,
                'modality': data.modality.value,
                'scores': data.scores,
                'confidence': data.confidence,
                'dominant_emotion': max(data.scores.items(), key=lambda x: x[1])[0] if data.scores else None
            }
            for data in self.emotion_history
            if (now - data.timestamp).total_seconds() <= time_window
        ]
        
        return history
    
    def get_modality_weights(self) -> Dict[str, float]:
        """Get the current weights for each modality."""
        return {modality.value: weight 
                for modality, weight in self.modality_weights.items() 
                if getattr(self, f'use_{modality.value}', False)}
    
    def set_modality_weight(self, modality: ModalityType, weight: float):
        """Set the weight for a specific modality."""
        if modality in self.modality_weights:
            self.modality_weights[modality] = max(0.0, min(1.0, weight))
            
            # Renormalize weights
            self._renormalize_weights()
    
    def _renormalize_weights(self):
        """Renormalize weights to sum to 1.0."""
        total = sum(self.modality_weights.values())
        if total > 0:
            self.modality_weights = {k: v / total for k, v in self.modality_weights.items()}

class MultiModalUI:
    """Streamlit UI for multi-modal emotion analysis."""
    
    def __init__(self, analyzer: MultiModalEmotionAnalyzer):
        """Initialize the UI with a MultiModalEmotionAnalyzer instance."""
        self.analyzer = analyzer
        self._setup_ui()
    
    def _setup_ui(self):
        """Set up the Streamlit UI components."""
        st.set_page_config(
            page_title="Multi-Modal Emotion Analysis",
            page_icon="🧠",
            layout="wide"
        )
        
        st.title("🧠 Multi-Modal Emotion Analysis")
        
        # Create tabs for different views
        self.tabs = st.tabs([
            "📊 Dashboard",
            "🔍 Modality Details",
            "⚙️ Settings"
        ])
        
        # Set up each tab
        with self.tabs[0]:  # Dashboard
            self._setup_dashboard_tab()
            
        with self.tabs[1]:  # Modality Details
            self._setup_modality_tab()
            
        with self.tabs[2]:  # Settings
            self._setup_settings_tab()
    
    def _setup_dashboard_tab(self):
        """Set up the dashboard tab."""
        st.subheader("Real-time Emotion Analysis")
        
        # Create columns for the main display
        col1, col2 = st.columns([1, 2])
        
        with col1:
            # Current emotion display
            self.emotion_display = st.empty()
            
            # Modality weights
            st.subheader("Modality Weights")
            self.weights_chart = st.empty()
            
        with col2:
            # Emotion timeline
            st.subheader("Emotion Timeline")
            self.timeline_chart = st.empty()
        
        # Emotion radar chart
        st.subheader("Emotion Profile")
        self.radar_chart = st.empty()
    
    def _setup_modality_tab(self):
        """Set up the modality details tab."""
        st.subheader("Modality Details")
        
        # Create tabs for each modality
        modality_tabs = st.tabs([
            "😊 Facial Expression",
            "🎙️ Speech",
            "📝 Text",
            "❤️ Physiological"
        ])
        
        # Set up each modality tab
        with modality_tabs[0]:  # Facial
            self._setup_facial_tab()
            
        with modality_tabs[1]:  # Speech
            self._setup_speech_tab()
            
        with modality_tabs[2]:  # Text
            self._setup_text_tab()
            
        with modality_tabs[3]:  # Physiological
            self._setup_physio_tab()
    
    def _setup_settings_tab(self):
        """Set up the settings tab."""
        st.subheader("Settings")
        
        # Modality weights
        st.write("### Modality Weights")
        
        # Get current weights
        weights = self.analyzer.get_modality_weights()
        
        # Create sliders for each modality
        new_weights = {}
        for modality, weight in weights.items():
            new_weight = st.slider(
                f"{modality.capitalize()} Weight",
                min_value=0.0,
                max_value=1.0,
                value=weight,
                step=0.05,
                help=f"Weight for {modality} modality"
            )
            new_weights[modality] = new_weight
        
        # Apply button
        if st.button("Apply Weights"):
            for modality, weight in new_weights.items():
                self.analyzer.set_modality_weight(ModalityType(modality), weight)
            st.success("Weights updated successfully!")
        
        # Analysis settings
        st.write("### Analysis Settings")
        
        # Time window
        self.time_window = st.slider(
            "Time Window (seconds)",
            min_value=5,
            max_value=300,
            value=60,
            step=5,
            help="Time window for emotion analysis"
        )
        
        # Confidence threshold
        self.confidence_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.05,
            help="Minimum confidence threshold for emotion detection"
        )
    
    def _setup_facial_tab(self):
        """Set up the facial expression analysis tab."""
        if not self.analyzer.use_face:
            st.warning("Facial expression analysis is disabled.")
            return
            
        st.write("### Facial Expression Analysis")
        
        # Display the latest facial analysis
        facial_data = self.analyzer.fused_emotions.get(ModalityType.FACIAL)
        
        if facial_data:
            # Display emotion scores
            st.write("#### Emotion Scores")
            
            # Create a DataFrame for the emotion scores
            df = pd.DataFrame(
                [(emotion.capitalize(), f"{score*100:.1f}%") 
                 for emotion, score in facial_data.scores.items()],
                columns=["Emotion", "Score"]
            )
            
            # Display as a bar chart
            fig = px.bar(
                df, 
                x="Emotion", 
                y="Score",
                color="Emotion",
                title="Facial Expression Analysis"
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Display confidence
            st.metric("Confidence", f"{facial_data.confidence*100:.1f}%")
            
            # Display raw data (if available)
            if hasattr(facial_data.raw_data, 'face_region'):
                st.write("#### Face Detection")
                st.write(f"Face region: {facial_data.raw_data.face_region}")
        else:
            st.info("No facial analysis data available. Make sure the camera is enabled and a face is visible.")
    
    def _setup_speech_tab(self):
        """Set up the speech emotion analysis tab."""
        if not self.analyzer.use_speech:
            st.warning("Speech emotion analysis is disabled.")
            return
            
        st.write("### Speech Emotion Analysis")
        
        # Display the latest speech analysis
        speech_data = self.analyzer.fused_emotions.get(ModalityType.SPEECH)
        
        if speech_data:
            # Display emotion scores
            st.write("#### Emotion Scores")
            
            # Create a DataFrame for the emotion scores
            df = pd.DataFrame(
                [(emotion.capitalize(), f"{score*100:.1f}%") 
                 for emotion, score in speech_data.scores.items()],
                columns=["Emotion", "Score"]
            )
            
            # Display as a bar chart
            fig = px.bar(
                df, 
                x="Emotion", 
                y="Score",
                color="Emotion",
                title="Speech Emotion Analysis"
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Display confidence
            st.metric("Confidence", f"{speech_data.confidence*100:.1f}%")
        else:
            st.info("No speech analysis data available. Try speaking into the microphone.")
    
    def _setup_text_tab(self):
        """Set up the text sentiment analysis tab."""
        if not self.analyzer.use_text:
            st.warning("Text sentiment analysis is disabled.")
            return
            
        st.write("### Text Sentiment Analysis")
        
        # Text input
        text_input = st.text_area(
            "Enter text to analyze:",
            height=150,
            placeholder="Type or paste text here..."
        )
        
        # Analyze button
        if st.button("Analyze Text") and text_input.strip():
            self.analyzer.add_text_data(text_input)
        
        # Display the latest text analysis
        text_data = self.analyzer.fused_emotions.get(ModalityType.TEXT)
        
        if text_data:
            # Display sentiment
            sentiment = "Positive" if text_data.scores['happy'] > 0.5 else \
                       "Negative" if text_data.scores['sad'] > 0.5 or text_data.scores['angry'] > 0.5 else \
                       "Neutral"
            
            st.write(f"#### Sentiment: {sentiment}")
            
            # Display emotion scores
            st.write("#### Emotion Scores")
            
            # Create a DataFrame for the emotion scores
            df = pd.DataFrame(
                [(emotion.capitalize(), f"{score*100:.1f}%") 
                 for emotion, score in text_data.scores.items()],
                columns=["Emotion", "Score"]
            )
            
            # Display as a bar chart
            fig = px.bar(
                df, 
                x="Emotion", 
                y="Score",
                color="Emotion",
                title="Text Emotion Analysis"
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Display confidence
            st.metric("Confidence", f"{text_data.confidence*100:.1f}%")
            
            # Display the analyzed text (truncated if too long)
            st.write("#### Analyzed Text")
            text_preview = text_data.raw_data
            if len(text_preview) > 200:
                text_preview = text_preview[:200] + "..."
            st.write(f'"{text_preview}"')
    
    def _setup_physio_tab(self):
        """Set up the physiological data analysis tab."""
        if not self.analyzer.use_physio:
            st.warning("Physiological data analysis is disabled.")
            return
            
        st.write("### Physiological Data Analysis")
        
        # Display the latest physiological data
        physio_data = self.analyzer.fused_emotions.get(ModalityType.PHYSIOLOGICAL)
        
        if physio_data and hasattr(physio_data.raw_data, 'heart_rate'):
            # Display metrics
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Heart Rate", f"{physio_data.raw_data.heart_rate:.1f} BPM")
                
            with col2:
                st.metric("HRV", f"{physio_data.raw_data.hrv or 0:.1f} ms")
                
            with col3:
                st.metric("GSR", f"{physio_data.raw_data.gsr or 0:.1f} μS")
            
            # Display emotion scores
            st.write("#### Inferred Emotion Scores")
            
            # Create a DataFrame for the emotion scores
            df = pd.DataFrame(
                [(emotion.capitalize(), f"{score*100:.1f}%") 
                 for emotion, score in physio_data.scores.items()],
                columns=["Emotion", "Score"]
            )
            
            # Display as a bar chart
            fig = px.bar(
                df, 
                x="Emotion", 
                y="Score",
                color="Emotion",
                title="Physiological Emotion Analysis"
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Display confidence
            st.metric("Confidence", f"{physio_data.confidence*100:.1f}%")
        else:
            st.info("No physiological data available. Make sure the device is connected and sending data.")
    
    def update_ui(self):
        """Update the UI with the latest data."""
        # Update the dashboard
        self._update_dashboard()
        
        # Update the modality details
        self._update_modality_details()
    
    def _update_dashboard(self):
        """Update the dashboard tab."""
        # Get the fused emotion result
        fused_result = self.analyzer.get_fused_emotion()
        
        if not fused_result:
            return
        
        # Update the emotion display
        with self.emotion_display.container():
            st.subheader("Current Emotion")
            
            # Get the dominant emotion and score
            emotion = fused_result['dominant_emotion']
            score = fused_result['scores'][emotion]
            
            # Map emotion to emoji
            emotion_emoji = {
                'happy': '😊',
                'sad': '😢',
                'angry': '😠',
                'fear': '😨',
                'surprise': '😲',
                'disgust': '🤢',
                'neutral': '😐'
            }.get(emotion, '❓')
            
            # Display the emotion
            st.markdown(f"""
            <div style="text-align: center;">
                <h1 style="font-size: 4rem; margin: 0;">{emotion_emoji}</h1>
                <h2 style="margin: 0.5rem 0 0.25rem 0;">{emotion.capitalize()}</h2>
                <p style="color: #636EFA; font-size: 1.5rem; margin: 0;">{score*100:.1f}%</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Update the weights chart
        self._update_weights_chart()
        
        # Update the timeline chart
        self._update_timeline_chart()
        
        # Update the radar chart
        self._update_radar_chart()
    
    def _update_weights_chart(self):
        """Update the modality weights chart."""
        # Get the current weights
        weights = self.analyzer.get_modality_weights()
        
        # Create a DataFrame for the weights
        df = pd.DataFrame(
            [(modality.capitalize(), weight) 
             for modality, weight in weights.items()],
            columns=["Modality", "Weight"]
        )
        
        # Create a bar chart
        fig = px.bar(
            df, 
            x="Modality", 
            y="Weight",
            color="Modality",
            title="Modality Weights"
        )
        
        # Update layout
        fig.update_layout(
            yaxis=dict(range=[0, 1]),
            showlegend=False
        )
        
        # Update the chart
        self.weights_chart.plotly_chart(fig, use_container_width=True)
    
    def _update_timeline_chart(self):
        """Update the emotion timeline chart."""
        # Get the emotion history
        history = self.analyzer.get_emotion_history(time_window=self.time_window)
        
        if not history:
            return
        
        # Create a DataFrame for the timeline
        timeline_data = []
        
        for entry in history:
            timestamp = entry['timestamp']
            scores = entry['scores']
            
            for emotion, score in scores.items():
                timeline_data.append({
                    'timestamp': timestamp,
                    'Emotion': emotion.capitalize(),
                    'Score': score
                })
        
        if not timeline_data:
            return
        
        df = pd.DataFrame(timeline_data)
        
        # Create the timeline chart
        fig = px.line(
            df, 
            x='timestamp', 
            y='Score',
            color='Emotion',
            title='Emotion Timeline'
        )
        
        # Update layout
        fig.update_layout(
            xaxis_title='Time',
            yaxis_title='Score',
            legend_title='Emotion',
            hovermode='x unified'
        )
        
        # Update the chart
        self.timeline_chart.plotly_chart(fig, use_container_width=True)
    
    def _update_radar_chart(self):
        """Update the emotion radar chart."""
        # Get the fused emotion result
        fused_result = self.analyzer.get_fused_emotion()
        
        if not fused_result:
            return
        
        # Create a DataFrame for the radar chart
        df = pd.DataFrame({
            'Emotion': [e.capitalize() for e in fused_result['scores'].keys()],
            'Score': [s * 100 for s in fused_result['scores'].values()]
        })
        
        # Create the radar chart
        fig = px.line_polar(
            df, 
            r='Score', 
            theta='Emotion',
            line_close=True,
            title='Emotion Profile'
        )
        
        # Update layout
        fig.update_traces(fill='toself')
        fig.update_polars(radialaxis=dict(visible=True, range=[0, 100]))
        
        # Update the chart
        self.radar_chart.plotly_chart(fig, use_container_width=True)
    
    def _update_modality_details(self):
        """Update the modality details tab."""
        # This is handled by Streamlit's reactive nature
        pass

def main():
    """Main function to run the multi-modal emotion analysis app."""
    # Initialize the analyzer with all modalities enabled
    analyzer = MultiModalEmotionAnalyzer(
        use_face=True,
        use_speech=True,
        use_text=True,
        use_physio=True
    )
    
    # Start the analyzer
    analyzer.start()
    
    try:
        # Create and run the UI
        ui = MultiModalUI(analyzer)
        
        # Main loop
        while True:
            ui.update_ui()
            time.sleep(0.1)  # Update at ~10 FPS
            
    except KeyboardInterrupt:
        print("Shutting down...")
    finally:
        # Make sure to stop the analyzer
        analyzer.stop()

if __name__ == "__main__":
    main()
