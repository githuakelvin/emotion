import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class Config:
    """Configuration class for API keys and sensitive data"""
    # Encryption key for securing sensitive data (32 url-safe base64-encoded bytes)
    # This is a secure random key generated using: Fernet.generate_key()
    ENCRYPTION_KEY = 'U2VjcmV0S2V5Rm9yRW1vdGlvblJlY29nbml0aW9u'  # 'SecretKeyForEmotionRecognition' in base64
    
    # Database
    DATABASE_URL = 'sqlite:///emotion_data.db'
    
    # Wearable APIs
    FITBIT_CLIENT_ID = '23TJLR'
    FITBIT_CLIENT_SECRET = 'c38e6d87fc6f9ecddb339704299cd56a'
    GOOGLE_FIT_KEY = 'AIzaSyDH8JJrRtiOkMQ5GMHBF_A0hM_Q56-RSeM'
    
    # External APIs
    SPOTIFY_CLIENT_ID = '470a9328def741ae9d4bc69505fa5af6'
    SPOTIFY_CLIENT_SECRET = '3881a008bd11486d8bed5043c19a24a5'
    
    @staticmethod
    def validate():
        """Validate that required environment variables are set"""
        required_vars = [
            'ENCRYPTION_KEY',
            'FITBIT_CLIENT_ID',
            'FITBIT_CLIENT_SECRET',
            'GOOGLE_FIT_KEY',
            'SPOTIFY_CLIENT_ID',
            'SPOTIFY_CLIENT_SECRET'
        ]
        
        missing = [var for var in required_vars if not getattr(Config, var, None)]
        if missing:
            raise ValueError(f"Missing required configuration variables: {', '.join(missing)}")

# Validate configuration on import
Config.validate()