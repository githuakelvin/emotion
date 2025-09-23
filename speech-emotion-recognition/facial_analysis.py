import cv2
import numpy as np
from deepface import DeepFace
from typing import Dict, List, Optional, Tuple
import threading
import queue
import time
import streamlit as st
from dataclasses import dataclass
from datetime import datetime

@dataclass
class FacialExpression:
    """Data class to store facial expression analysis results."""
    timestamp: datetime
    emotions: Dict[str, float]
    dominant_emotion: str
    face_region: Optional[Tuple[int, int, int, int]] = None  # x, y, w, h
    face_landmarks: Optional[np.ndarray] = None

class FaceAnalyzer:
    """Class for real-time facial expression analysis using webcam."""
    
    def __init__(self, 
                 model_name: str = 'DeepFace', 
                 detector_backend: str = 'opencv',
                 target_size: Tuple[int, int] = (48, 48),
                 time_window: int = 60):
        """Initialize the face analyzer.
        
        Args:
            model_name: Name of the emotion recognition model (default: 'DeepFace')
            detector_backend: Backend to use for face detection (default: 'opencv')
            target_size: Target size for face images (default: (48, 48))
            time_window: Time window in seconds for emotion history (default: 60)
        """
        self.model_name = model_name
        self.detector_backend = detector_backend
        self.target_size = target_size
        self.time_window = time_window
        
        # Initialize face detection model
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        # Initialize variables
        self.is_analyzing = False
        self.frame_queue = queue.Queue(maxsize=1)
        self.emotion_history: List[FacialExpression] = []
        self.lock = threading.Lock()
        self.analysis_thread = None
        self.capture_thread = None
        self.cap = None
        
        # Emotion labels
        self.emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
    
    def start_analysis(self):
        """Start the face analysis in a separate thread."""
        if self.is_analyzing:
            return
            
        self.is_analyzing = True
        
        # Initialize webcam
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise RuntimeError("Could not open webcam")
            
        # Start capture thread
        self.capture_thread = threading.Thread(target=self._capture_frames)
        self.capture_thread.daemon = True
        self.capture_thread.start()
        
        # Start analysis thread
        self.analysis_thread = threading.Thread(target=self._analyze_frames)
        self.analysis_thread.daemon = True
        self.analysis_thread.start()
    
    def stop_analysis(self):
        """Stop the face analysis and release resources."""
        self.is_analyzing = False
        
        if self.capture_thread and self.capture_thread.is_alive():
            self.capture_thread.join(timeout=1.0)
            
        if self.analysis_thread and self.analysis_thread.is_alive():
            self.analysis_thread.join(timeout=1.0)
            
        if self.cap and self.cap.isOpened():
            self.cap.release()
    
    def _capture_frames(self):
        """Capture frames from the webcam and add them to the queue."""
        while self.is_analyzing and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                continue
                
            # Convert to RGB (DeepFace expects RGB)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Add frame to queue (replace if queue is full)
            if self.frame_queue.full():
                try:
                    self.frame_queue.get_nowait()
                except queue.Empty:
                    pass
            
            self.frame_queue.put(rgb_frame)
            time.sleep(0.03)  # ~30 FPS
    
    def _analyze_frames(self):
        """Analyze frames from the queue for facial expressions."""
        while self.is_analyzing:
            try:
                # Get frame from queue with timeout
                frame = self.frame_queue.get(timeout=1.0)
                
                # Detect faces
                faces = self._detect_faces(frame)
                
                if faces:
                    # Analyze the first face found
                    face = faces[0]
                    x, y, w, h = face['box']
                    face_region = frame[y:y+h, x:x+w]
                    
                    # Analyze emotions
                    try:
                        # Use DeepFace for emotion analysis
                        analysis = DeepFace.analyze(
                            img_path=face_region,
                            actions=['emotion'],
                            enforce_detection=False,
                            detector_backend=self.detector_backend,
                            silent=True
                        )
                        
                        if analysis and 'emotion' in analysis[0]:
                            emotions = analysis[0]['emotion']
                            dominant_emotion = max(emotions.items(), key=lambda x: x[1])[0]
                            
                            # Create facial expression data point
                            expression = FacialExpression(
                                timestamp=datetime.now(),
                                emotions=emotions,
                                dominant_emotion=dominant_emotion,
                                face_region=(x, y, w, h)
                            )
                            
                            # Add to history
                            with self.lock:
                                self.emotion_history.append(expression)
                                
                                # Remove old data points
                                current_time = datetime.now()
                                self.emotion_history = [
                                    exp for exp in self.emotion_history
                                    if (current_time - exp.timestamp).total_seconds() <= self.time_window
                                ]
                                
                    except Exception as e:
                        print(f"Error in emotion analysis: {e}")
                        
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Error in analysis thread: {e}")
                time.sleep(0.1)
    
    def _detect_faces(self, frame: np.ndarray) -> List[Dict]:
        """Detect faces in a frame using OpenCV's Haar Cascade.
        
        Args:
            frame: Input frame in RGB format
            
        Returns:
            List of detected faces with bounding boxes and landmarks
        """
        try:
            # Convert to grayscale for face detection
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            
            # Detect faces
            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30)
            )
            
            # Convert to DeepFace format
            result = []
            for (x, y, w, h) in faces:
                result.append({
                    'box': [x, y, w, h],
                    'confidence': 1.0,  # Placeholder
                    'keypoints': {
                        'left_eye': (x + w//3, y + h//3),
                        'right_eye': (x + 2*w//3, y + h//3),
                        'nose': (x + w//2, y + h//2),
                        'mouth_left': (x + w//3, y + 2*h//3),
                        'mouth_right': (x + 2*w//3, y + 2*h//3)
                    }
                })
                
            return result
            
        except Exception as e:
            print(f"Error in face detection: {e}")
            return []
    
    def get_current_emotion(self) -> Optional[Dict]:
        """Get the current emotion analysis.
        
        Returns:
            Dictionary with emotion data or None if no data available
        """
        with self.lock:
            if not self.emotion_history:
                return None
                
            # Get the most recent analysis
            latest = self.emotion_history[-1]
            
            return {
                'timestamp': latest.timestamp,
                'emotions': latest.emotions,
                'dominant_emotion': latest.dominant_emotion,
                'face_region': latest.face_region
            }
    
    def get_emotion_history(self, time_window: Optional[int] = None) -> List[Dict]:
        """Get emotion history within the specified time window.
        
        Args:
            time_window: Time window in seconds (default: use instance time_window)
            
        Returns:
            List of emotion data points within the time window
        """
        if time_window is None:
            time_window = self.time_window
            
        now = datetime.now()
        
        with self.lock:
            return [
                {
                    'timestamp': exp.timestamp,
                    'emotions': exp.emotions,
                    'dominant_emotion': exp.dominant_emotion,
                    'face_region': exp.face_region
                }
                for exp in self.emotion_history
                if (now - exp.timestamp).total_seconds() <= time_window
            ]
    
    def get_emotion_stats(self, time_window: Optional[int] = None) -> Dict:
        """Get emotion statistics over the specified time window.
        
        Args:
            time_window: Time window in seconds (default: use instance time_window)
            
        Returns:
            Dictionary with emotion statistics
        """
        history = self.get_emotion_history(time_window)
        if not history:
            return {}
            
        # Calculate average emotion probabilities
        avg_emotions = {emotion: [] for emotion in self.emotion_labels}
        
        for point in history:
            for emotion, prob in point['emotions'].items():
                if emotion in avg_emotions:
                    avg_emotions[emotion].append(prob)
        
        avg_emotions = {k: np.mean(v) if v else 0.0 for k, v in avg_emotions.items()}
        
        # Get dominant emotion
        dominant_emotion = max(avg_emotions.items(), key=lambda x: x[1])[0]
        
        return {
            'avg_emotions': avg_emotions,
            'dominant_emotion': dominant_emotion,
            'total_samples': len(history),
            'time_window_seconds': time_window or self.time_window
        }

class FacialAnalysisUI:
    """Streamlit UI component for facial expression analysis."""
    
    def __init__(self, analyzer: FaceAnalyzer):
        """Initialize the UI with a FaceAnalyzer instance."""
        self.analyzer = analyzer
        self._setup_ui()
    
    def _setup_ui(self):
        """Set up the Streamlit UI components."""
        st.title("😊 Facial Expression Analysis")
        
        # Create columns for controls and status
        col1, col2 = st.columns([1, 3])
        
        with col1:
            self._setup_controls()
            
        with col2:
            self._setup_status()
        
        # Create placeholders for visualizations
        self.video_placeholder = st.empty()
        self.emotion_graph_placeholder = st.empty()
        self.stats_placeholder = st.empty()
    
    def _setup_controls(self):
        """Set up the control panel."""
        st.subheader("Controls")
        
        # Start/Stop button
        if 'is_analyzing' not in st.session_state:
            st.session_state.is_analyzing = False
            
        if st.button("🎥 Start Camera" if not st.session_state.is_analyzing else "⏹️ Stop Camera"):
            if not st.session_state.is_analyzing:
                try:
                    self.analyzer.start_analysis()
                    st.session_state.is_analyzing = True
                    st.rerun()
                except Exception as e:
                    st.error(f"Failed to start camera: {e}")
            else:
                self.analyzer.stop_analysis()
                st.session_state.is_analyzing = False
                st.rerun()
        
        # Analysis settings
        st.subheader("Settings")
        self.time_window = st.slider(
            "Time Window (seconds):", 
            min_value=10, 
            max_value=300, 
            value=60, 
            step=10,
            help="Time window for emotion analysis in seconds"
        )
        
        # Display system status
        st.subheader("System Status")
        self.status_text = st.empty()
        if st.session_state.is_analyzing:
            self.status_text.success("✅ Analysis in progress...")
        else:
            self.status_text.info("ℹ️ Ready to start analysis")
    
    def _setup_status(self):
        """Set up the status display."""
        st.subheader("Current Emotion")
        self.current_emotion_placeholder = st.empty()
        self.emotion_gauge_placeholder = st.empty()
    
    def update_ui(self):
        """Update the UI with the latest analysis results."""
        if st.session_state.is_analyzing:
            # Get current emotion
            current_emotion = self.analyzer.get_current_emotion()
            
            # Update status
            self.status_text.success("✅ Analysis in progress...")
            
            # Update current emotion display
            self._update_current_emotion(current_emotion)
            
            # Update emotion history graph
            self._update_emotion_graph()
            
            # Update statistics
            self._update_statistics()
    
    def _update_current_emotion(self, emotion_data: Optional[Dict]):
        """Update the current emotion display."""
        if not emotion_data:
            self.current_emotion_placeholder.info("No face detected. Please position your face in front of the camera.")
            return
            
        dominant_emotion = emotion_data['dominant_emotion']
        dominant_prob = emotion_data['emotions'].get(dominant_emotion, 0) / 100.0  # Convert from percentage
        
        # Map emotions to emojis and colors
        emotion_emojis = {
            'neutral': ('😐', '#636EFA'),
            'happy': ('😊', '#00CC96'),
            'sad': ('😢', '#636EFA'),
            'angry': ('😠', '#EF553B'),
            'fear': ('😨', '#AB63FA'),
            'disgust': ('🤢', '#FFA15A'),
            'surprise': ('😲', '#19D3F3')
        }
        
        emoji, color = emotion_emojis.get(dominant_emotion, ('❓', '#000000'))
        
        # Update the emotion display
        self.current_emotion_placeholder.markdown(
            f"""
            <div style="text-align: center;">
                <h1 style="font-size: 4rem; margin: 0;">{emoji}</h1>
                <h2 style="margin: 0.5rem 0 0.25rem 0;">{dominant_emotion.capitalize()}</h2>
                <p style="color: {color}; font-size: 1.5rem; margin: 0;">{dominant_prob*100:.1f}%</p>
            </div>
            """,
            unsafe_allow_html=True
        )
    
    def _update_emotion_graph(self):
        """Update the emotion history graph."""
        history = self.analyzer.get_emotion_history(self.time_window)
        
        if not history:
            self.emotion_graph_placeholder.info("Collecting data...")
            return
            
        # Create a DataFrame for plotting
        df = pd.DataFrame([{
            'timestamp': point['timestamp'],
            **{emotion: prob / 100.0 for emotion, prob in point['emotions'].items()}
        } for point in history])
        
        # Create the plot
        fig = go.Figure()
        
        # Add a trace for each emotion
        for emotion in df.columns[1:]:  # Skip timestamp column
            fig.add_trace(go.Scatter(
                x=df['timestamp'],
                y=df[emotion],
                mode='lines+markers',
                name=emotion.capitalize(),
                line=dict(width=2)
            ))
        
        # Update layout
        fig.update_layout(
            title="Emotion History",
            xaxis_title="Time",
            yaxis_title="Probability",
            legend_title="Emotions",
            hovermode="x unified",
            height=300
        )
        
        # Update the placeholder
        self.emotion_graph_placeholder.plotly_chart(fig, use_container_width=True)
    
    def _update_statistics(self):
        """Update the statistics display."""
        stats = self.analyzer.get_emotion_stats(self.time_window)
        
        if not stats:
            self.stats_placeholder.info("No statistics available yet.")
            return
            
        # Create a DataFrame for the statistics
        stats_df = pd.DataFrame(
            [(k.capitalize(), f"{v:.1f}%") for k, v in stats['avg_emotions'].items()],
            columns=['Emotion', 'Average Probability']
        )
        
        # Sort by probability (descending)
        stats_df = stats_df.sort_values('Average Probability', ascending=False)
        
        # Display the statistics
        with self.stats_placeholder.container():
            st.subheader("Emotion Statistics")
            
            # Display dominant emotion
            dominant_emoji = {
                'neutral': '😐', 'happy': '😊', 'sad': '😢', 
                'angry': '😠', 'fear': '😨', 'disgust': '🤢', 'surprise': '😲'
            }.get(stats['dominant_emotion'].lower(), '❓')
            
            st.metric(
                label=f"Dominant Emotion ({stats['time_window_seconds']}s window)",
                value=f"{stats['dominant_emotion'].capitalize()} {dominant_emoji}"
            )
            
            # Display the statistics table
            st.dataframe(
                stats_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    'Emotion': st.column_config.TextColumn("Emotion"),
                    'Average Probability': st.column_config.ProgressColumn(
                        "Average Probability",
                        format="%s",
                        min_value=0,
                        max_value=100,
                    )
                }
            )

def main():
    """Main function to run the facial analysis app."""
    st.set_page_config(
        page_title="Facial Expression Analysis",
        page_icon="😊",
        layout="wide"
    )
    
    # Initialize the analyzer
    analyzer = FaceAnalyzer()
    
    # Create and run the UI
    ui = FacialAnalysisUI(analyzer)
    
    # Update the UI in a loop
    while True:
        ui.update_ui()
        time.sleep(0.1)  # Update at ~10 FPS

if __name__ == "__main__":
    main()
