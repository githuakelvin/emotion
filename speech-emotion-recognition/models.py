"""
Model Loading and Management

This module handles loading and managing machine learning models.
"""
import os
import joblib
import numpy as np
from typing import Tuple, Optional, Dict, Any
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelManager:
    """Manages loading and using machine learning models."""
    
    def __init__(self, model_dir: str = 'model'):
        """
        Initialize the model manager.
        
        Args:
            model_dir: Directory containing model files
        """
        self.model_dir = model_dir
        self.model = None
        self.scaler = None
        self.label_encoder = None
        self.is_loaded = False
        
    def load_models(self) -> bool:
        """
        Load all required models and preprocessing objects.
        
        Returns:
            bool: True if all models loaded successfully, False otherwise
        """
        try:
            # Load the main model
            model_path = os.path.join(self.model_dir, 'speech_emotion_model.h5')
            if not os.path.exists(model_path):
                logger.error(f"Model file not found: {model_path}")
                return False
                
            # Load the scaler
            scaler_path = os.path.join(self.model_dir, 'scaler.joblib')
            if not os.path.exists(scaler_path):
                logger.error(f"Scaler file not found: {scaler_path}")
                return False
                
            # Load the label encoder
            label_encoder_path = os.path.join(self.model_dir, 'label_encoder.joblib')
            if not os.path.exists(label_encoder_path):
                logger.error(f"Label encoder file not found: {label_encoder_path}")
                return False
            
            # Load the models
            try:
                from tensorflow.keras.models import load_model as load_keras_model
                self.model = load_keras_model(model_path)
                self.scaler = joblib.load(scaler_path)
                self.label_encoder = joblib.load(label_encoder_path)
                self.is_loaded = True
                logger.info("Successfully loaded all models and preprocessing objects")
                return True
                
            except Exception as e:
                logger.error(f"Error loading models: {str(e)}")
                self.is_loaded = False
                return False
                
        except Exception as e:
            logger.error(f"Unexpected error in load_models: {str(e)}")
            self.is_loaded = False
            return False
    
    def predict_emotion(self, features: np.ndarray) -> Tuple[Optional[str], float]:
        """
        Predict emotion from audio features.
        
        Args:
            features: Extracted audio features
            
        Returns:
            tuple: (predicted_emotion, confidence) or (None, 0.0) if prediction fails
        """
        if not self.is_loaded:
            logger.error("Models not loaded. Call load_models() first.")
            return None, 0.0
            
        try:
            # Scale features
            features_scaled = self.scaler.transform(features.reshape(1, -1))
            
            # Predict
            predictions = self.model.predict(features_scaled, verbose=0)
            predicted_index = np.argmax(predictions[0])
            confidence = float(predictions[0][predicted_index])
            
            # Decode the prediction
            predicted_emotion = self.label_encoder.inverse_transform([predicted_index])[0]
            
            return predicted_emotion, confidence
            
        except Exception as e:
            logger.error(f"Error during prediction: {str(e)}")
            return None, 0.0
    
    def get_model_summary(self) -> Dict[str, Any]:
        """
        Get a summary of the loaded models.
        
        Returns:
            Dictionary containing model information
        """
        if not self.is_loaded:
            return {"status": "Models not loaded"}
            
        return {
            "status": "Models loaded successfully",
            "model_type": str(type(self.model).__name__),
            "input_shape": self.model.input_shape if hasattr(self.model, 'input_shape') else "N/A",
            "output_shape": self.model.output_shape if hasattr(self.model, 'output_shape') else "N/A",
            "num_classes": len(self.label_encoder.classes_) if hasattr(self.label_encoder, 'classes_') else "N/A",
            "classes": list(self.label_encoder.classes_) if hasattr(self.label_encoder, 'classes_') else []
        }

# Global instance
model_manager = ModelManager()

def load_models() -> bool:
    """
    Load all required models.
    
    Returns:
        bool: True if all models loaded successfully, False otherwise
    """
    return model_manager.load_models()

def predict_emotion(features: np.ndarray) -> Tuple[Optional[str], float]:
    """
    Predict emotion from audio features.
    
    Args:
        features: Extracted audio features
        
    Returns:
        tuple: (predicted_emotion, confidence) or (None, 0.0) if prediction fails
    """
    return model_manager.predict_emotion(features)

def get_models_status() -> Dict[str, Any]:
    """
    Get the status of the models.
    
    Returns:
        Dictionary containing model status information
    """
    return model_manager.get_model_summary()
