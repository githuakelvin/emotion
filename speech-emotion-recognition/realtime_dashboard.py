import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional
import threading
import time

from realtime_analyzer import RealTimeAnalyzer, EmotionDataPoint

class RealTimeDashboard:
    """Class for the real-time emotion analysis dashboard."""
    
    def __init__(self, analyzer: RealTimeAnalyzer):
        """Initialize the dashboard with a RealTimeAnalyzer instance."""
        self.analyzer = analyzer
        self._setup_ui()
        
    def _setup_ui(self):
        """Set up the Streamlit UI components."""
        st.title("🎙️ Real-Time Emotion Analysis")
        
        # Create columns for controls and status
        col1, col2 = st.columns([1, 3])
        
        with col1:
            self._setup_controls()
            
        with col2:
            self._setup_status()
            
        # Create tabs for different visualizations
        self.tab1, self.tab2, self.tab3 = st.tabs([
            "📊 Live Emotion Graph", 
            "📈 Emotion Trends", 
            "📋 Emotion Statistics"
        ])
        
        # Create placeholders for the visualizations
        self.live_graph_placeholder = self.tab1.empty()
        self.trend_graph_placeholder = self.tab2.empty()
        self.stats_placeholder = self.tab3.empty()
        
        # Add a placeholder for the audio visualization
        self.audio_placeholder = st.empty()
    
    def _setup_controls(self):
        """Set up the control panel."""
        st.subheader("Controls")
        
        # Start/Stop button
        if 'is_analyzing' not in st.session_state:
            st.session_state.is_analyzing = False
            
        if st.button("🎤 Start Analysis" if not st.session_state.is_analyzing else "⏹️ Stop Analysis"):
            if not st.session_state.is_analyzing:
                self.analyzer.start_recording()
                st.session_state.is_analyzing = True
                st.rerun()
            else:
                self.analyzer.stop_recording()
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
            help="Time window for analysis in seconds"
        )
        
        self.update_interval = st.slider(
            "Update Interval (ms):", 
            min_value=100, 
            max_value=2000, 
            value=500, 
            step=100,
            help="How often to update the visualizations"
        )
        
        # Display system status
        st.subheader("System Status")
        status_text = st.empty()
        if st.session_state.is_analyzing:
            status_text.success("✅ Analysis in progress...")
        else:
            status_text.info("ℹ️ Ready to start analysis")
    
    def _setup_status(self):
        """Set up the status display."""
        st.subheader("Current Emotion")
        self.current_emotion_placeholder = st.empty()
        self.emotion_gauge_placeholder = st.empty()
        
        # Add a placeholder for the emotion wheel
        st.subheader("Emotion Wheel")
        self.emotion_wheel_placeholder = st.empty()
    
    def update_dashboard(self):
        """Update all dashboard components."""
        while True:
            try:
                if st.session_state.is_analyzing:
                    # Get emotion history for the selected time window
                    history = self.analyzer.get_emotion_history(self.time_window)
                    
                    # Update the live graph
                    self._update_live_graph(history)
                    
                    # Update the trend analysis
                    self._update_trend_analysis(history)
                    
                    # Update the statistics
                    self._update_statistics(history)
                    
                    # Update the current emotion display
                    self._update_current_emotion(history[-1] if history else None)
                    
                    # Update the audio visualization
                    self._update_audio_visualization()
                
                # Sleep for the update interval
                time.sleep(self.update_interval / 1000)
                
            except Exception as e:
                st.error(f"Error updating dashboard: {e}")
                time.sleep(1)
    
    def _update_live_graph(self, history: List[Dict]):
        """Update the live emotion graph."""
        if not history:
            self.live_graph_placeholder.info("No data available yet. Start speaking to see the analysis.")
            return
            
        # Convert history to DataFrame for easier manipulation
        df = pd.DataFrame([{
            'timestamp': point['timestamp'],
            **point['emotions']
        } for point in history])
        
        # Create the figure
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
            title="Live Emotion Analysis",
            xaxis_title="Time",
            yaxis_title="Probability",
            legend_title="Emotions",
            hovermode="x unified",
            height=400
        )
        
        # Update the placeholder with the new figure
        self.live_graph_placeholder.plotly_chart(fig, use_container_width=True)
    
    def _update_trend_analysis(self, history: List[Dict]):
        """Update the trend analysis graph."""
        if len(history) < 2:
            self.trend_graph_placeholder.info("Collecting more data for trend analysis...")
            return
            
        # Convert history to DataFrame
        df = pd.DataFrame([{
            'timestamp': point['timestamp'],
            **point['emotions'],
            'dominant_emotion': point['dominant_emotion']
        } for point in history])
        
        # Resample to smooth the data
        df.set_index('timestamp', inplace=True)
        df_resampled = df.resample('1S').mean().interpolate()
        
        # Calculate rolling average
        window_size = min(10, len(df_resampled) // 2 or 1)
        df_smoothed = df_resampled.rolling(window=window_size, min_periods=1).mean()
        
        # Create the figure
        fig = go.Figure()
        
        # Add a trace for each emotion
        for emotion in df_smoothed.columns[:-1]:  # Skip dominant_emotion column
            fig.add_trace(go.Scatter(
                x=df_smoothed.index,
                y=df_smoothed[emotion],
                mode='lines',
                name=emotion.capitalize(),
                line=dict(width=2)
            ))
        
        # Add dominant emotion as a scatter plot
        dominant_emotions = df[df['dominant_emotion'] != df['dominant_emotion'].shift(1)]
        if not dominant_emotions.empty:
            fig.add_trace(go.Scatter(
                x=dominant_emotions.index,
                y=[1.05] * len(dominant_emotions),
                mode='markers+text',
                text=dominant_emotions['dominant_emotion'].str.capitalize(),
                textposition='top center',
                marker=dict(size=10, symbol='diamond'),
                name='Dominant Emotion',
                showlegend=False
            ))
        
        # Update layout
        fig.update_layout(
            title="Emotion Trends (Smoothed)",
            xaxis_title="Time",
            yaxis_title="Probability",
            legend_title="Emotions",
            hovermode="x unified",
            height=400
        )
        
        # Update the placeholder with the new figure
        self.trend_graph_placeholder.plotly_chart(fig, use_container_width=True)
    
    def _update_statistics(self, history: List[Dict]):
        """Update the statistics display."""
        if not history:
            self.stats_placeholder.info("No data available yet. Start speaking to see statistics.")
            return
            
        # Calculate statistics
        stats = self.analyzer.get_emotion_stats(self.time_window)
        
        if not stats:
            self.stats_placeholder.warning("Insufficient data for statistics.")
            return
        
        # Create a DataFrame for the statistics
        stats_df = pd.DataFrame(
            [(k.capitalize(), f"{v*100:.1f}%") for k, v in stats['avg_emotions'].items()],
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
            
            # Display additional stats
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Samples Collected", stats['total_samples'])
            with col2:
                st.metric("Update Interval", f"{self.update_interval}ms")
    
    def _update_current_emotion(self, current_point: Optional[Dict]):
        """Update the current emotion display."""
        if not current_point:
            self.current_emotion_placeholder.info("No current emotion data available.")
            return
            
        dominant_emotion = current_point['dominant_emotion']
        dominant_prob = current_point['emotions'][dominant_emotion]
        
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
        
        emoji, color = emotion_emojis.get(dominant_emotion.lower(), ('❓', '#888888'))
        
        # Display the current emotion
        with self.current_emotion_placeholder.container():
            st.markdown(
                f"""
                <div style="text-align: center;">
                    <h1 style="font-size: 4rem; margin: 0;">{emoji}</h1>
                    <h2 style="margin: 0.5rem 0 0.25rem 0;">{dominant_emotion.capitalize()}</h2>
                    <p style="color: {color}; font-size: 1.5rem; margin: 0;">{dominant_prob*100:.1f}%</p>
                </div>
                """,
                unsafe_allow_html=True
            )
        
        # Create a gauge chart for the current emotion
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=dominant_prob * 100,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': f"{dominant_emotion.capitalize()} Confidence"},
            gauge={
                'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': color},
                'bar': {'color': color},
                'steps': [
                    {'range': [0, 100], 'color': 'lightgray'}
                ],
                'threshold': {
                    'line': {'color': color, 'width': 4},
                    'thickness': 0.75,
                    'value': dominant_prob * 100
                }
            }
        ))
        
        fig.update_layout(
            height=200,
            margin=dict(l=20, r=20, t=30, b=10)
        )
        
        self.emotion_gauge_placeholder.plotly_chart(fig, use_container_width=True)
        
        # Update the emotion wheel
        self._update_emotion_wheel(current_point['emotions'])
    
    def _update_emotion_wheel(self, emotions: Dict[str, float]):
        """Update the emotion wheel visualization."""
        # Create a DataFrame for the radar chart
        df = pd.DataFrame({
            'emotion': list(emotions.keys()),
            'value': [v * 100 for v in emotions.values()]
        })
        
        # Create the radar chart
        fig = px.line_polar(
            df, 
            r='value', 
            theta='emotion', 
            line_close=True,
            range_r=[0, 100],
            template="plotly_white"
        )
        
        fig.update_traces(
            fill='toself',
            line=dict(color='#636EFA', width=2)
        )
        
        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 100],
                    tickfont=dict(size=10)
                ),
                angularaxis=dict(
                    rotation=90,
                    direction="clockwise"
                )
            ),
            showlegend=False,
            height=300,
            margin=dict(l=20, r=20, t=10, b=10)
        )
        
        self.emotion_wheel_placeholder.plotly_chart(fig, use_container_width=True)
    
    def _update_audio_visualization(self):
        """Update the audio waveform visualization."""
        if not hasattr(self.analyzer, 'audio_data') or self.analyzer.audio_data is None:
            return
            
        # Get the most recent audio data
        audio_data = self.analyzer.audio_data
        
        # Create a simple waveform visualization
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            y=audio_data,
            line=dict(color='#636EFA', width=1),
            fill='tozeroy',
            fillcolor='rgba(99, 110, 250, 0.2)'
        ))
        
        fig.update_layout(
            title="Audio Waveform",
            showlegend=False,
            xaxis=dict(showgrid=False, showticklabels=False),
            yaxis=dict(showgrid=False, range=[-1, 1]),
            height=100,
            margin=dict(l=10, r=10, t=30, b=10)
        )
        
        self.audio_placeholder.plotly_chart(fig, use_container_width=True)

def main():
    """Main function to run the dashboard."""
    st.set_page_config(
        page_title="Real-Time Emotion Analysis",
        page_icon="🎭",
        layout="wide"
    )
    
    # Initialize the analyzer (you'll need to pass your model here)
    analyzer = RealTimeAnalyzer(model=None)  # Replace None with your model
    
    # Create and run the dashboard
    dashboard = RealTimeDashboard(analyzer)
    dashboard.update_dashboard()

if __name__ == "__main__":
    main()
