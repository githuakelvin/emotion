import os
from config import Config

def setup_environment():
    """Helper script to set up environment variables"""
    print("Setting up environment variables...")
    
    # Create .env file if it doesn't exist
    if not os.path.exists('.env'):
        with open('.env', 'w') as f:
            f.write("""# Wearable APIs
FITBIT_CLIENT_ID=your_fitbit_client_id_here
FITBIT_CLIENT_SECRET=your_fitbit_client_secret_here

# Encryption
ENCRYPTION_KEY=your_secure_encryption_key_here
""")
        print("Created .env template file. Please update it with your actual keys.")
    else:
        print(".env file already exists.")
    
    # Validate configuration
    try:
        Config.validate()
        print("Configuration validated successfully.")
    except ValueError as e:
        print(f"Configuration error: {e}")
        print("Please set the required environment variables.")

if __name__ == "__main__":
    setup_environment()