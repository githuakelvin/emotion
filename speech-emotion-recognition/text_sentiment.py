import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime
import re
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

@dataclass
class SentimentAnalysis:
    """Data class to store sentiment analysis results."""
    timestamp: datetime
    text: str
    polarity: float  # -1.0 to 1.0
    subjectivity: float  # 0.0 to 1.0
    sentiment: str  # 'positive', 'negative', 'neutral'
    emotion_scores: Dict[str, float]  # Emotion probabilities
    dominant_emotion: str

class TextSentimentAnalyzer:
    """Class for analyzing text sentiment and emotions."""
    
    def __init__(self, model_type: str = 'vader'):
        """Initialize the text sentiment analyzer.
        
        Args:
            model_type: Type of sentiment model to use ('textblob' or 'vader')
        """
        self.model_type = model_type
        self.analyzer = None
        self.emotion_lexicon = self._load_emotion_lexicon()
        
        if model_type == 'vader':
            self.analyzer = SentimentIntensityAnalyzer()
    
    def _load_emotion_lexicon(self) -> Dict[str, Dict[str, float]]:
        """Load a basic emotion lexicon.
        
        Returns:
            Dictionary mapping words to emotion scores
        """
        # This is a simplified version - in a real application, you'd use a more comprehensive lexicon
        return {
            'happy': {'happy': 1.0, 'sad': 0.0, 'angry': 0.0, 'fear': 0.0, 'surprise': 0.2, 'disgust': 0.0},
            'sad': {'happy': 0.0, 'sad': 1.0, 'angry': 0.2, 'fear': 0.3, 'surprise': 0.1, 'disgust': 0.1},
            'angry': {'happy': 0.0, 'sad': 0.2, 'angry': 1.0, 'fear': 0.3, 'surprise': 0.4, 'disgust': 0.5},
            'fear': {'happy': 0.0, 'sad': 0.3, 'angry': 0.2, 'fear': 1.0, 'surprise': 0.5, 'disgust': 0.2},
            'surprise': {'happy': 0.3, 'sad': 0.1, 'angry': 0.2, 'fear': 0.3, 'surprise': 1.0, 'disgust': 0.1},
            'disgust': {'happy': 0.0, 'sad': 0.2, 'angry': 0.4, 'fear': 0.3, 'surprise': 0.2, 'disgust': 1.0},
        }
    
    def analyze_text(self, text: str) -> SentimentAnalysis:
        """Analyze the sentiment and emotions in a text.
        
        Args:
            text: Input text to analyze
            
        Returns:
            SentimentAnalysis object with analysis results
        """
        # Clean the text
        cleaned_text = self._clean_text(text)
        
        # Get sentiment scores
        if self.model_type == 'textblob':
            polarity, subjectivity = self._analyze_with_textblob(cleaned_text)
        else:  # vader
            polarity, subjectivity = self._analyze_with_vader(cleaned_text)
        
        # Get emotion scores
        emotion_scores = self._analyze_emotions(cleaned_text)
        
        # Determine dominant emotion
        dominant_emotion = max(emotion_scores.items(), key=lambda x: x[1])[0] if emotion_scores else 'neutral'
        
        # Determine overall sentiment
        if polarity > 0.05:
            sentiment = 'positive'
        elif polarity < -0.05:
            sentiment = 'negative'
        else:
            sentiment = 'neutral'
        
        return SentimentAnalysis(
            timestamp=datetime.now(),
            text=text,
            polarity=polarity,
            subjectivity=subjectivity,
            sentiment=sentiment,
            emotion_scores=emotion_scores,
            dominant_emotion=dominant_emotion
        )
    
    def _clean_text(self, text: str) -> str:
        """Clean and preprocess the input text."""
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'https?://\S+|www\.\S+', '', text)
        
        # Remove HTML tags
        text = re.sub(r'<.*?>', '', text)
        
        # Remove punctuation
        text = re.sub(r'[^\w\s]', '', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text
    
    def _analyze_with_textblob(self, text: str) -> Tuple[float, float]:
        """Analyze sentiment using TextBlob.
        
        Returns:
            Tuple of (polarity, subjectivity)
        """
        blob = TextBlob(text)
        return blob.sentiment.polarity, blob.sentiment.subjectivity
    
    def _analyze_with_vader(self, text: str) -> Tuple[float, float]:
        """Analyze sentiment using VADER.
        
        Returns:
            Tuple of (polarity, subjectivity_estimate)
        """
        scores = self.analyzer.polarity_scores(text)
        
        # Convert VADER scores to be in the same range as TextBlob
        # VADER: -1 to 1, TextBlob: -1 to 1 for polarity, 0 to 1 for subjectivity
        polarity = scores['compound']
        
        # Estimate subjectivity based on the difference between pos and neg scores
        # This is an approximation since VADER doesn't provide subjectivity
        pos = scores['pos']
        neg = scores['neg']
        neu = scores['neu']
        
        # Subjectivity is higher when there are more extreme positive or negative terms
        subjectivity = 1.0 - neu
        
        return polarity, subjectivity
    
    def _analyze_emotions(self, text: str) -> Dict[str, float]:
        """Analyze emotions in the text.
        
        Returns:
            Dictionary mapping emotions to scores
        """
        # Simple word-level emotion analysis using the emotion lexicon
        words = text.split()
        emotion_scores = {
            'happy': 0.0,
            'sad': 0.0,
            'angry': 0.0,
            'fear': 0.0,
            'surprise': 0.0,
            'disgust': 0.0
        }
        
        # Count emotion words
        emotion_counts = {emotion: 0 for emotion in emotion_scores}
        
        for word in words:
            if word in self.emotion_lexicon:
                for emotion, score in self.emotion_lexicon[word].items():
                    emotion_scores[emotion] += score
                    if score > 0.5:  # Only count strong emotion indicators
                        emotion_counts[emotion] += 1
        
        # Normalize scores
        total = sum(emotion_scores.values())
        if total > 0:
            emotion_scores = {k: v / total for k, v in emotion_scores.items()}
        
        # Add a small amount of neutral probability
        neutral_prob = 0.1
        emotion_scores = {k: v * (1 - neutral_prob) for k, v in emotion_scores.items()}
        emotion_scores['neutral'] = neutral_prob
        
        return emotion_scores

class TextSentimentUI:
    """Streamlit UI component for text sentiment analysis."""
    
    def __init__(self, analyzer: TextSentimentAnalyzer):
        """Initialize the UI with a TextSentimentAnalyzer instance."""
        self.analyzer = analyzer
        self._setup_ui()
    
    def _setup_ui(self):
        """Set up the Streamlit UI components."""
        st.title("📝 Text Sentiment Analysis")
        
        # Text input
        self.text_input = st.text_area(
            "Enter your text here:",
            height=150,
            placeholder="Type or paste your text to analyze sentiment and emotions..."
        )
        
        # Analyze button
        self.analyze_button = st.button("🔍 Analyze Text")
        
        # Results section
        self.results_placeholder = st.empty()
        self.emotion_chart_placeholder = st.empty()
        self.sentiment_gauge_placeholder = st.empty()
    
    def update_ui(self):
        """Update the UI with analysis results."""
        if self.analyze_button and self.text_input.strip():
            # Analyze the text
            analysis = self.analyzer.analyze_text(self.text_input)
            
            # Display results
            self._display_results(analysis)
    
    def _display_results(self, analysis: SentimentAnalysis):
        """Display the analysis results."""
        # Display sentiment
        sentiment_emoji = {
            'positive': '😊',
            'negative': '😢',
            'neutral': '😐'
        }.get(analysis.sentiment.lower(), '❓')
        
        with self.results_placeholder.container():
            st.subheader("Analysis Results")
            
            # Sentiment summary
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Sentiment", f"{analysis.sentiment.capitalize()} {sentiment_emoji}")
            
            with col2:
                st.metric("Polarity", f"{analysis.polarity:.2f}")
            
            with col3:
                st.metric("Subjectivity", f"{analysis.subjectivity:.2f}")
            
            # Emotion scores
            st.subheader("Emotion Analysis")
            
            # Create a DataFrame for the emotion scores
            emotions_df = pd.DataFrame(
                [(k.capitalize(), f"{v*100:.1f}%") for k, v in analysis.emotion_scores.items()],
                columns=['Emotion', 'Score']
            )
            
            # Sort by score (descending)
            emotions_df = emotions_df.sort_values('Score', ascending=False)
            
            # Display the emotion scores
            st.dataframe(
                emotions_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    'Emotion': st.column_config.TextColumn("Emotion"),
                    'Score': st.column_config.ProgressColumn(
                        "Score",
                        format="%s",
                        min_value=0,
                        max_value=100,
                    )
                }
            )
            
            # Display the sentiment gauge
            self._display_sentiment_gauge(analysis.polarity)
            
            # Display the emotion radar chart
            self._display_emotion_radar(analysis.emotion_scores)
    
    def _display_sentiment_gauge(self, polarity: float):
        """Display a gauge chart for sentiment polarity."""
        # Create the gauge chart
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=polarity * 100,  # Scale to 0-100
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Sentiment Polarity"},
            gauge={
                'axis': {'range': [-100, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                'bar': {'color': "darkblue"},
                'steps': [
                    {'range': [-100, 0], 'color': "lightcoral"},
                    {'range': [0, 100], 'color': "lightgreen"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': polarity * 100
                }
            }
        ))
        
        fig.update_layout(
            height=300,
            margin=dict(l=20, r=20, t=30, b=10)
        )
        
        self.sentiment_gauge_placeholder.plotly_chart(fig, use_container_width=True)
    
    def _display_emotion_radar(self, emotion_scores: Dict[str, float]):
        """Display a radar chart for emotion scores."""
        # Create a DataFrame for the radar chart
        df = pd.DataFrame({
            'emotion': list(emotion_scores.keys()),
            'score': [v * 100 for v in emotion_scores.values()]  # Convert to percentage
        })
        
        # Create the radar chart
        fig = px.line_polar(
            df, 
            r='score', 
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
            height=400,
            margin=dict(l=20, r=20, t=30, b=20)
        )
        
        self.emotion_chart_placeholder.plotly_chart(fig, use_container_width=True)

def main():
    """Main function to run the text sentiment analysis app."""
    st.set_page_config(
        page_title="Text Sentiment Analysis",
        page_icon="📝",
        layout="wide"
    )
    
    # Initialize the analyzer
    analyzer = TextSentimentAnalyzer(model_type='vader')
    
    # Create and run the UI
    ui = TextSentimentUI(analyzer)
    ui.update_ui()

if __name__ == "__main__":
    import pandas as pd
    import plotly.graph_objects as go
    import plotly.express as px
    import streamlit as st
    
    main()
