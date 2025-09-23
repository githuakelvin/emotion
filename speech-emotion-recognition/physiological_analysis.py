import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime
import time
import random
import threading
import queue

@dataclass
class PhysiologicalData:
    """Data class to store physiological data points."""
    timestamp: datetime
    heart_rate: float  # BPM
    hrv: Optional[float] = None  # Heart Rate Variability (ms)
    gsr: Optional[float] = None  # Galvanic Skin Response (μS)
    temperature: Optional[float] = None  # Skin temperature (°C)

class HeartRateMonitor:
    """Class for simulating or connecting to a heart rate monitor."""
    
    def __init__(self, mode: str = 'simulate', device_id: Optional[str] = None):
        """Initialize the heart rate monitor.
        
        Args:
            mode: Operation mode ('simulate' or 'device')
            device_id: ID of the device to connect to (if using a real device)
        """
        self.mode = mode
        self.device_id = device_id
        self.is_monitoring = False
        self.data_queue = queue.Queue()
        self.thread = None
        
        # Base heart rate (BPM)
        self.base_heart_rate = 72.0
        
        # For simulation
        self.simulated_emotion = 'neutral'
        self.simulated_activity = 'resting'
        self.simulation_running = False
    
    def start_monitoring(self):
        """Start monitoring heart rate."""
        if self.is_monitoring:
            return
            
        self.is_monitoring = True
        
        if self.mode == 'simulate':
            self.thread = threading.Thread(target=self._simulate_heart_rate)
        else:
            self.thread = threading.Thread(target=self._read_from_device)
            
        self.thread.daemon = True
        self.thread.start()
    
    def stop_monitoring(self):
        """Stop monitoring heart rate."""
        self.is_monitoring = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.0)
    
    def update_simulation_params(self, emotion: str, activity: str = 'resting'):
        """Update simulation parameters based on emotion and activity.
        
        Args:
            emotion: Current emotion ('happy', 'sad', 'angry', 'fear', 'neutral')
            activity: Current activity level ('resting', 'active', 'intense')
        """
        self.simulated_emotion = emotion
        self.simulated_activity = activity
    
    def _simulate_heart_rate(self):
        """Simulate heart rate data based on emotion and activity."""
        # Base heart rate based on activity
        activity_factors = {
            'resting': 1.0,
            'active': 1.3,
            'intense': 1.7
        }
        
        # Heart rate modifiers based on emotion
        emotion_modifiers = {
            'happy': 1.1,
            'sad': 0.95,
            'angry': 1.25,
            'fear': 1.3,
            'surprise': 1.2,
            'disgust': 1.05,
            'neutral': 1.0
        }
        
        # HRV modifiers based on emotion (higher = more variable)
        hrv_modifiers = {
            'happy': 1.2,
            'sad': 0.8,
            'angry': 1.4,
            'fear': 1.5,
            'surprise': 1.3,
            'disgust': 1.1,
            'neutral': 1.0
        }
        
        while self.is_monitoring:
            try:
                # Calculate base heart rate with activity and emotion modifiers
                activity_factor = activity_factors.get(self.simulated_activity, 1.0)
                emotion_modifier = emotion_modifiers.get(self.simulated_emotion, 1.0)
                hrv_modifier = hrv_modifiers.get(self.simulated_emotion, 1.0)
                
                # Add some random variation
                random_variation = random.uniform(-2.0, 2.0)
                
                # Calculate heart rate (BPM)
                heart_rate = self.base_heart_rate * activity_factor * emotion_modifier + random_variation
                
                # Ensure heart rate is within reasonable bounds
                heart_rate = max(40.0, min(heart_rate, 180.0))
                
                # Calculate HRV (ms)
                base_hrv = 50.0  # ms
                hrv = base_hrv * hrv_modifier * random.uniform(0.8, 1.2)
                
                # Simulate GSR (Galvanic Skin Response)
                gsr = self._simulate_gsr(emotion_modifier)
                
                # Simulate skin temperature
                temperature = self._simulate_temperature(emotion_modifier)
                
                # Create data point
                data_point = PhysiologicalData(
                    timestamp=datetime.now(),
                    heart_rate=heart_rate,
                    hrv=hrv,
                    gsr=gsr,
                    temperature=temperature
                )
                
                # Add to queue
                if self.data_queue.qsize() < 10:  # Limit queue size
                    self.data_queue.put(data_point)
                
                # Sleep for ~1 second (adjust for desired sample rate)
                time.sleep(1.0)
                
            except Exception as e:
                print(f"Error in heart rate simulation: {e}")
                time.sleep(1.0)
    
    def _simulate_gsr(self, emotion_modifier: float) -> float:
        """Simulate Galvanic Skin Response."""
        # Base GSR in microsiemens (μS)
        base_gsr = 5.0
        
        # GSR increases with higher emotional arousal
        gsr = base_gsr * (emotion_modifier ** 2)
        
        # Add some random variation
        gsr *= random.uniform(0.9, 1.1)
        
        return gsr
    
    def _simulate_temperature(self, emotion_modifier: float) -> float:
        """Simulate skin temperature."""
        # Base temperature in Celsius
        base_temp = 32.0
        
        # Temperature increases with some emotions (e.g., anger, fear)
        # and decreases with others (e.g., sadness)
        if self.simulated_emotion in ['angry', 'fear']:
            temp = base_temp + 1.0 * (emotion_modifier - 1.0) * 2.0
        elif self.simulated_emotion == 'sad':
            temp = base_temp - 0.5
        else:
            temp = base_temp
        
        # Add some random variation
        temp += random.uniform(-0.2, 0.2)
        
        return temp
    
    def _read_from_device(self):
        """Read data from a real heart rate monitoring device."""
        # This is a placeholder for actual device integration
        # In a real implementation, this would connect to the device's API
        
        while self.is_monitoring:
            try:
                # Simulate device reading (replace with actual device code)
                heart_rate = self.base_heart_rate * random.uniform(0.95, 1.05)
                
                data_point = PhysiologicalData(
                    timestamp=datetime.now(),
                    heart_rate=heart_rate,
                    hrv=random.uniform(30.0, 70.0),
                    gsr=random.uniform(3.0, 15.0),
                    temperature=random.uniform(31.0, 33.0)
                )
                
                if self.data_queue.qsize() < 10:
                    self.data_queue.put(data_point)
                
                time.sleep(1.0)
                
            except Exception as e:
                print(f"Error reading from device: {e}")
                time.sleep(1.0)
    
    def get_latest_data(self, timeout: float = 1.0) -> Optional[PhysiologicalData]:
        """Get the latest physiological data point.
        
        Args:
            timeout: Maximum time to wait for data (seconds)
            
        Returns:
            Latest PhysiologicalData or None if no data is available
        """
        try:
            return self.data_queue.get(timeout=timeout)
        except queue.Empty:
            return None
    
    def get_data_history(self, time_window: float = 60.0) -> List[PhysiologicalData]:
        """Get physiological data history within the specified time window.
        
        Args:
            time_window: Time window in seconds
            
        Returns:
            List of PhysiologicalData within the time window
        """
        current_time = datetime.now()
        history = []
        
        # Create a temporary queue to hold data points we want to keep
        temp_queue = queue.Queue()
        
        while not self.data_queue.empty():
            try:
                data = self.data_queue.get_nowait()
                
                # Check if data is within the time window
                if (current_time - data.timestamp).total_seconds() <= time_window:
                    history.append(data)
                    temp_queue.put(data)  # Keep in the queue
                    
            except queue.Empty:
                break
        
        # Put the data we want to keep back in the queue
        while not temp_queue.empty():
            self.data_queue.put(temp_queue.get())
        
        return history

class PhysiologicalAnalysisUI:
    """Streamlit UI component for physiological data analysis."""
    
    def __init__(self, monitor: HeartRateMonitor):
        """Initialize the UI with a HeartRateMonitor instance."""
        self.monitor = monitor
        self._setup_ui()
    
    def _setup_ui(self):
        """Set up the Streamlit UI components."""
        st.title("❤️ Physiological Data Analysis")
        
        # Create columns for controls and status
        col1, col2 = st.columns([1, 3])
        
        with col1:
            self._setup_controls()
            
        with col2:
            self._setup_status()
        
        # Create tabs for different visualizations
        self.tab1, self.tab2 = st.tabs(["📈 Real-time Data", "📊 Analysis"])
        
        # Create placeholders for the visualizations
        with self.tab1:
            self.heart_rate_placeholder = st.empty()
            self.hrv_placeholder = st.empty()
            
        with self.tab2:
            self.analysis_placeholder = st.empty()
    
    def _setup_controls(self):
        """Set up the control panel."""
        st.subheader("Controls")
        
        # Start/Stop button
        if 'is_monitoring' not in st.session_state:
            st.session_state.is_monitoring = False
            
        if st.button("❤️ Start Monitoring" if not st.session_state.is_monitoring else "⏹️ Stop Monitoring"):
            if not st.session_state.is_monitoring:
                self.monitor.start_monitoring()
                st.session_state.is_monitoring = True
                st.rerun()
            else:
                self.monitor.stop_monitoring()
                st.session_state.is_monitoring = False
                st.rerun()
        
        # Simulation settings
        st.subheader("Simulation Settings")
        
        # Only show simulation controls if in simulation mode
        if self.monitor.mode == 'simulate':
            self.sim_emotion = st.selectbox(
                "Simulated Emotion",
                options=['neutral', 'happy', 'sad', 'angry', 'fear', 'surprise', 'disgust'],
                index=0
            )
            
            self.sim_activity = st.selectbox(
                "Simulated Activity Level",
                options=['resting', 'active', 'intense'],
                index=0
            )
            
            if st.button("Update Simulation"):
                self.monitor.update_simulation_params(self.sim_emotion, self.sim_activity)
        
        # Display system status
        st.subheader("System Status")
        self.status_text = st.empty()
        if st.session_state.is_monitoring:
            self.status_text.success("✅ Monitoring in progress...")
        else:
            self.status_text.info("ℹ️ Ready to start monitoring")
    
    def _setup_status(self):
        """Set up the status display."""
        st.subheader("Current Metrics")
        
        # Create columns for metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Heart Rate", "-- BPM", "--")
            self.heart_rate_metric = st.empty()
            
        with col2:
            st.metric("HRV", "-- ms", "--")
            self.hrv_metric = st.empty()
            
        with col3:
            st.metric("GSR", "-- μS", "--")
            self.gsr_metric = st.empty()
            
        with col4:
            st.metric("Temperature", "-- °C", "--")
            self.temp_metric = st.empty()
    
    def update_ui(self):
        """Update the UI with the latest data."""
        if st.session_state.is_monitoring:
            # Get the latest data point
            data = self.monitor.get_latest_data(timeout=0.1)
            
            if data:
                # Update metrics
                self.heart_rate_metric.metric("Heart Rate", f"{data.heart_rate:.1f} BPM")
                self.hrv_metric.metric("HRV", f"{data.hrv:.1f} ms")
                self.gsr_metric.metric("GSR", f"{data.gsr:.1f} μS")
                self.temp_metric.metric("Temperature", f"{data.temperature:.1f} °C")
                
                # Update visualizations
                self._update_heart_rate_chart()
                self._update_analysis()
    
    def _update_heart_rate_chart(self):
        """Update the heart rate chart with historical data."""
        # Get historical data (last 60 seconds)
        history = self.monitor.get_data_history(time_window=60.0)
        
        if not history:
            self.heart_rate_placeholder.info("Collecting data...")
            return
        
        # Create a DataFrame for plotting
        df = pd.DataFrame([{
            'timestamp': point.timestamp,
            'Heart Rate (BPM)': point.heart_rate,
            'HRV (ms)': point.hrv,
            'GSR (μS)': point.gsr,
            'Temperature (°C)': point.temperature
        } for point in history])
        
        # Create the figure
        fig = go.Figure()
        
        # Add heart rate trace
        fig.add_trace(go.Scatter(
            x=df['timestamp'],
            y=df['Heart Rate (BPM)'],
            mode='lines+markers',
            name='Heart Rate',
            line=dict(color='#EF553B', width=2)
        ))
        
        # Update layout
        fig.update_layout(
            title="Heart Rate Over Time",
            xaxis_title="Time",
            yaxis_title="BPM",
            showlegend=True,
            height=300,
            margin=dict(l=20, r=20, t=40, b=20)
        )
        
        # Update the placeholder
        self.heart_rate_placeholder.plotly_chart(fig, use_container_width=True)
        
        # Create HRV chart
        self._update_hrv_chart(df)
    
    def _update_hrv_chart(self, df):
        """Update the HRV chart."""
        fig = go.Figure()
        
        # Add HRV trace
        fig.add_trace(go.Scatter(
            x=df['timestamp'],
            y=df['HRV (ms)'],
            mode='lines+markers',
            name='HRV',
            line=dict(color='#00CC96', width=2)
        ))
        
        # Update layout
        fig.update_layout(
            title="Heart Rate Variability (HRV)",
            xaxis_title="Time",
            yaxis_title="HRV (ms)",
            showlegend=True,
            height=250,
            margin=dict(l=20, r=20, t=40, b=20)
        )
        
        # Update the placeholder
        self.hrv_placeholder.plotly_chart(fig, use_container_width=True)
    
    def _update_analysis(self):
        """Update the analysis section."""
        # Get historical data (last 5 minutes)
        history = self.monitor.get_data_history(time_window=300.0)
        
        if not history:
            self.analysis_placeholder.info("Collecting more data for analysis...")
            return
        
        # Calculate statistics
        heart_rates = [point.heart_rate for point in history]
        hrvs = [point.hrv for point in history if point.hrv is not None]
        gsrs = [point.gsr for point in history if point.gsr is not None]
        temps = [point.temperature for point in history if point.temperature is not None]
        
        with self.analysis_placeholder.container():
            st.subheader("Physiological Analysis")
            
            # Create columns for metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Avg Heart Rate", f"{np.mean(heart_rates):.1f} BPM")
            
            with col2:
                st.metric("Avg HRV", f"{np.mean(hrvs):.1f} ms" if hrvs else "--")
            
            with col3:
                st.metric("Avg GSR", f"{np.mean(gsrs):.1f} μS" if gsrs else "--")
            
            with col4:
                st.metric("Avg Temp", f"{np.mean(temps):.1f} °C" if temps else "--")
            
            # Add interpretation
            st.subheader("Interpretation")
            
            # Simple interpretation based on heart rate and HRV
            avg_hr = np.mean(heart_rates)
            avg_hrv = np.mean(hrvs) if hrvs else 50.0  # Default if no HRV data
            
            if avg_hr > 100:
                st.warning("⚠️ Elevated heart rate detected. This could indicate stress, physical activity, or excitement.")
            elif avg_hr < 60:
                st.info("ℹ️ Lower than average heart rate. This is normal for athletes or during relaxation.")
            
            if hrvs and avg_hrv < 30:
                st.warning("⚠️ Low HRV detected. This may indicate stress or fatigue.")
            
            # Add a correlation plot if we have enough data
            if len(heart_rates) > 10 and hrvs:
                self._plot_correlation(heart_rates, hrvs)
    
    def _plot_correlation(self, heart_rates, hrvs):
        """Plot correlation between heart rate and HRV."""
        # Ensure we have the same number of samples
        min_len = min(len(heart_rates), len(hrvs))
        heart_rates = heart_rates[:min_len]
        hrvs = hrvs[:min_len]
        
        # Calculate correlation
        correlation = np.corrcoef(heart_rates, hrvs)[0, 1]
        
        # Create the plot
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=heart_rates,
            y=hrvs,
            mode='markers',
            name='HR vs HRV',
            marker=dict(
                color=heart_rates,
                colorscale='RdBu_r',
                showscale=True,
                colorbar=dict(title='Heart Rate (BPM)')
            )
        ))
        
        # Add trendline
        z = np.polyfit(heart_rates, hrvs, 1)
        p = np.poly1d(z)
        fig.add_trace(go.Scatter(
            x=sorted(heart_rates),
            y=p(sorted(heart_rates)),
            mode='lines',
            name='Trend',
            line=dict(color='black', dash='dash')
        ))
        
        # Update layout
        fig.update_layout(
            title=f"Heart Rate vs. HRV (r = {correlation:.2f})",
            xaxis_title="Heart Rate (BPM)",
            yaxis_title="HRV (ms)",
            showlegend=True,
            height=400,
            margin=dict(l=20, r=20, t=40, b=20)
        )
        
        st.plotly_chart(fig, use_container_width=True)

def main():
    """Main function to run the physiological analysis app."""
    st.set_page_config(
        page_title="Physiological Data Analysis",
        page_icon="❤️",
        layout="wide"
    )
    
    # Initialize the heart rate monitor (in simulation mode)
    monitor = HeartRateMonitor(mode='simulate')
    
    # Create and run the UI
    ui = PhysiologicalAnalysisUI(monitor)
    
    # Update the UI in a loop
    while True:
        ui.update_ui()
        time.sleep(0.5)  # Update at 2 FPS

if __name__ == "__main__":
    import pandas as pd
    import plotly.graph_objects as go
    import streamlit as st
    
    main()
