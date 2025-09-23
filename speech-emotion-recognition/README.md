# Speech Emotion Recognition & Voice Assistant

A deep learning-based application that recognizes emotions from speech patterns and provides an interactive voice assistant, built with TensorFlow, Streamlit, and speech recognition technologies.

## Features

- **Real-time Emotion Detection**: Analyze audio files to detect emotions like happy, sad, angry, fearful, disgust, and neutral.
- **Interactive Voice Assistant**: Speak naturally to get responses, music recommendations, and guided therapy exercises.
- **Emotion-based Music Recommendations**: Get personalized song suggestions based on your current emotional state.
- **Guided Therapy Exercises**: Access voice-guided breathing, gratitude, and grounding exercises.
- **Interactive Web Interface**: User-friendly web interface built with Streamlit for easy interaction.
- **Detailed Analysis**: Provides visualizations and detailed analysis of detected emotions and audio characteristics.
- **Model Training**: Includes scripts for training and evaluating the emotion recognition model.

## Demo

[Insert GIF or screenshot of the application here]

## Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/speech-emotion-recognition.git
   cd speech-emotion-recognition
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   # For basic functionality
   pip install -r requirements.txt
   
   # For voice assistant features
   pip install -r requirements_voice.txt
   
   # On Windows, you might need to install PyAudio manually
   # Download the appropriate wheel file from https://www.lfd.uci.edu/~gohlke/pythonlibs/#pyaudio
   # Then install it using pip, for example:
   # pip install PyAudio-0.2.11-cp39-cp39-win_amd64.whl
   ```

## Usage

### Running the Web Application

```bash
streamlit run app.py
```

Then open your browser and navigate to `http://localhost:8501`

### Using the Voice Assistant

1. Click the "🎙️ Start Voice Assistant" button in the sidebar
2. Allow microphone access when prompted by your browser
3. Try saying:
   - "Recommend me some music" - For emotion-based music suggestions
   - "Guide me through a therapy exercise" - For guided relaxation exercises
   - "I'm feeling [emotion]" - To get a response tailored to your emotion

### Quick Actions
- Click "🎵 Music Recommendations" for song suggestions based on your current emotion
- Click "🧘 Therapy Exercise" to start a guided relaxation session

### Training the Model

1. Place your audio files in the `AudioWAV` directory with the naming convention: `[ActorID]_[Sentence]_[Emotion]_XX.wav`

2. Run the training script:
   ```bash
   python train_model.py
   ```

   This will:
   - Extract features from audio files
   - Train the model
   - Save the trained model to the `model` directory
   - Generate evaluation metrics and visualizations

## Project Structure

```
speech-emotion-recognition/
├── app.py                # Streamlit web application
├── voice_assistant.py    # Voice assistant implementation
├── train_model.py        # Model training script
├── utils.py              # Utility functions
├── find_dataset.py       # Dataset processing utilities
├── requirements.txt      # Core Python dependencies
├── requirements_voice.txt # Voice assistant dependencies
├── AudioWAV/             # Directory for audio files
│   └── *.wav            # Audio files (not included in repo)
└── model/                # Trained models and preprocessing objects
    ├── speech_emotion_model.h5
    ├── scaler.joblib
    └── label_encoder.joblib
```

## Dataset

This project uses the CREMA-D dataset for training. The dataset should be placed in the `AudioWAV` directory with the following naming convention:

```
[SpeakerID]_[Vocalization]_[Emotion]_[Intensity].wav
```

Example: `1001_DFA_ANG_XX.wav`

## Voice Assistant Features

The voice assistant component includes:

1. **Speech Recognition**:
   - Real-time speech-to-text conversion
   - Noise reduction and voice activity detection
   - Support for multiple languages

2. **Emotion-based Responses**:
   - Context-aware responses based on detected emotions
   - Empathetic interactions
   - Support for multiple emotional states

3. **Music Recommendations**:
   - Emotion-based song suggestions
   - Direct YouTube integration for playback
   - Diverse music genres for different moods

4. **Therapy Exercises**:
   - Guided breathing exercises
   - Gratitude practice
   - 5-4-3-2-1 grounding technique
   - Progressive muscle relaxation

## Model Architecture

The model uses a combination of audio features including:
- Mel-frequency cepstral coefficients (MFCCs)
- Chroma features
- Mel spectrogram features

These features are processed through a deep neural network for emotion classification.

## Troubleshooting

### Microphone Access Issues
- Ensure your microphone is properly connected and configured
- Check browser permissions to allow microphone access
- Try using Chrome or Firefox for best results

### Audio Processing Errors
- Make sure you have the latest version of PyAudio installed
- Check that your audio drivers are up to date
- Try using a different audio input device if available

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

When contributing to the voice assistant features, please ensure:
1. Test all voice interactions thoroughly
2. Maintain consistent voice response styles
3. Add appropriate error handling for speech recognition
4. Update documentation for any new features

## License

[Your License Here]

## Acknowledgments

- [CREMA-D Dataset](https://github.com/CheyneyComputerScience/CREMA-D)
- [Librosa](https://librosa.org/) for audio feature extraction
- [TensorFlow](https://www.tensorflow.org/) for deep learning
- [Streamlit](https://streamlit.io/) for the web interface
