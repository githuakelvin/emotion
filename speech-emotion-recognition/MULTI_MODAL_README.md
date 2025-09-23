# Multi-Modal Emotion Analysis System

This system integrates multiple modalities (facial expressions, speech, text, and physiological signals) to provide robust emotion recognition. The system is designed to be modular, allowing for easy extension and customization.

## Features

- **Facial Expression Analysis**: Real-time emotion detection from webcam feed
- **Speech Emotion Recognition**: Analysis of speech patterns and tone
- **Text Sentiment Analysis**: Understanding emotions from written text
- **Physiological Data Integration**: Heart rate, HRV, and other biometrics
- **Multi-Modal Fusion**: Combines data from all sources for more accurate emotion detection
- **Real-time Dashboard**: Interactive visualization of emotion analysis

## Architecture

```
speech-emotion-recognition/
├── facial_analysis.py       # Facial expression analysis module
├── text_sentiment.py        # Text sentiment analysis module
├── physiological_analysis.py # Physiological data analysis
├── multimodal_integration.py # Multi-modal fusion and integration
├── requirements_multi_modal.txt  # Dependencies
└── MULTI_MODAL_README.md    # This file
```

## Installation

1. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate

2. Install dependencies:
   ```bash
   pip install -r requirements_unified.txt

3. Download required NLTK data:
   ```python
   python -c "import nltk; nltk.download('punkt'); nltk.download('vader_lexicon')"
   ```

4. Download the DeepFace models (will happen automatically on first run):
   ```python
   from deepface import DeepFace
   DeepFace.build_model('Facenet')
   ```
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements_multi_modal.txt
   ```

3. Download additional resources:
   ```bash
   python -m spacy download en_core_web_sm
   python -m nltk.downloader punkt vader_lexicon
   ```

## Usage

### Running the Multi-Modal Dashboard

```bash
streamlit run multimodal_integration.py
```

### Using Individual Modules

#### Facial Analysis
```python
from facial_analysis import FaceAnalyzer

analyzer = FaceAnalyzer()
analyzer.start_analysis()

# In a real application, you would process frames in a loop
# analyzer.process_frame(frame)

analyzer.stop_analysis()
```

#### Text Sentiment Analysis
```python
from text_sentiment import TextSentimentAnalyzer

analyzer = TextSentimentAnalyzer()
analysis = analyzer.analyze_text("I'm feeling great today!")
print(f"Dominant emotion: {analysis.dominant_emotion}")
```

#### Physiological Analysis
```python
from physiological_analysis import HeartRateMonitor

monitor = HeartRateMonitor(mode='simulate')
monitor.start_monitoring()

# In a real application, you would read data in a loop
# data = monitor.get_latest_data()

monitor.stop_monitoring()
```

## Configuration

The system can be configured by modifying the parameters in the respective modules. Key configuration options include:

- **Facial Analysis**: Model paths, confidence thresholds
- **Speech Analysis**: Audio sample rate, frame sizes
- **Text Analysis**: Sentiment analysis models, emotion lexicons
- **Physiological Analysis**: Device settings, sampling rates
- **Multi-Modal Fusion**: Modality weights, fusion strategies

## Customization

### Adding New Modalities

1. Create a new module for your modality (e.g., `gesture_analysis.py`)
2. Implement the analysis logic
3. Add the modality to the `MultiModalEmotionAnalyzer` class
4. Update the UI to display the new modality's data

### Modifying Fusion Strategy

Edit the `_fuse_modalities` method in `multimodal_integration.py` to implement custom fusion logic.

## Troubleshooting

### Common Issues

1. **Webcam not working**:
   - Check if the webcam is connected and accessible
   - Verify that no other application is using the webcam

2. **Dependency issues**:
   - Make sure all dependencies are installed correctly
   - Try creating a fresh virtual environment

3. **Performance problems**:
   - Reduce the frame rate or resolution
   - Disable less important modalities

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- [DeepFace](https://github.com/serengil/deepface) for facial expression analysis
- [Librosa](https://librosa.org/) for audio processing
- [Hugging Face](https://huggingface.co/) for transformer models
- [Streamlit](https://streamlit.io/) for the web interface
