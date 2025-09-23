import os
import json
import base64
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from config import Config

class KeyManager:
    """Secure API key management with encryption"""
    
    def __init__(self):
        # Ensure the key is 32 bytes and URL-safe base64-encoded
        key = self._ensure_valid_key(Config.ENCRYPTION_KEY)
        self.cipher = Fernet(key)
    
    def _ensure_valid_key(self, key):
        """Ensure the key is 32 bytes and URL-safe base64-encoded"""
        # If key is already in base64, use it directly
        if len(key) == 44 and key.endswith('='):
            try:
                return key.encode()
            except Exception:
                pass
        
        # Otherwise, derive a key from the provided string
        salt = b'salt_'  # Add some salt for key derivation
        kdf = PBKDF2HMAC(
            algorithm=hashes.SHA256(),
            length=32,
            salt=salt,
            iterations=100000,
        )
        key_bytes = key.encode()
        derived_key = base64.urlsafe_b64encode(kdf.derive(key_bytes))
        return derived_key
    
    def encrypt_value(self, value):
        """Encrypt a sensitive value"""
        if not value:
            return None
        try:
            return self.cipher.encrypt(value.encode()).decode()
        except Exception as e:
            print(f"Encryption error: {e}")
            return None
    
    def decrypt_value(self, encrypted_value):
        """Decrypt a sensitive value"""
        if not encrypted_value:
            return None
        return self.cipher.decrypt(encrypted_value.encode()).decode()
    
    def save_keys_to_file(self, keys_dict, filepath="encrypted_keys.json"):
        """Encrypt and save keys to a file"""
        encrypted_data = {key: self.encrypt_value(value) for key, value in keys_dict.items()}
        with open(filepath, 'w') as f:
            json.dump(encrypted_data, f)
    
    def load_keys_from_file(self, filepath="encrypted_keys.json"):
        """Load and decrypt keys from a file"""
        if not os.path.exists(filepath):
            return {}
        
        with open(filepath, 'r') as f:
            encrypted_data = json.load(f)
        
        return {key: self.decrypt_value(value) for key, value in encrypted_data.items()}

# Initialize key manager
key_manager = KeyManager()