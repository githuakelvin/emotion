"""
Installation and dependency checker for the Speech Emotion Recognition project.
Run this script to verify all required dependencies are installed and working.
"""
import sys
import subprocess
import importlib
import platform
from typing import Dict, List, Tuple

# Define required packages with their import names and versions
REQUIRED_PACKAGES = {
    'numpy': ('numpy', '1.21.0'),
    'pandas': ('pandas', '1.3.0'),
    'tensorflow': ('tensorflow', '2.6.0'),
    'tf-keras': ('tensorflow.keras', '2.10.0'),
    'librosa': ('librosa', '0.8.1'),
    'sounddevice': ('sounddevice', '0.4.2'),
    'deepface': ('deepface', '0.0.79'),
    'opencv-python': ('cv2', '4.5.0'),
    'streamlit': ('streamlit', '1.0.0'),
    'plotly': ('plotly', '5.3.0'),
    'pyaudio': ('pyaudio', '0.2.11'),
    'soundfile': ('soundfile', '0.10.3'),
    'webrtcvad': ('webrtcvad', '2.0.10'),
    'nltk': ('nltk', '3.6.2'),
    'spacy': ('spacy', '3.1.0'),
    'textblob': ('textblob', '0.17.1'),
    'vaderSentiment': ('vaderSentiment', '3.3.2'),
    'joblib': ('joblib', '1.0.1'),
    'matplotlib': ('matplotlib', '3.4.0'),
    'seaborn': ('seaborn', '0.11.0'),
}

def check_python_version() -> Tuple[bool, str]:
    """Check if the Python version meets the requirements."""
    required_version = (3, 8)
    current_version = sys.version_info[:2]
    
    if current_version >= required_version:
        return True, f"Python {'.'.join(map(str, current_version))} (>=3.8.0)"
    return False, f"Python {'.'.join(map(str, current_version))} (requires 3.8+)"

def check_package(package_name: str, import_name: str, min_version: str) -> Tuple[bool, str]:
    """Check if a package is installed and meets the version requirement."""
    try:
        module = importlib.import_module(import_name)
        version = getattr(module, '__version__', 'unknown')
        
        if version != 'unknown':
            from pkg_resources import parse_version
            if parse_version(version) >= parse_version(min_version):
                return True, f"{package_name} {version} (>= {min_version})"
            return False, f"{package_name} {version} (requires >= {min_version})"
        return True, f"{package_name} (version unknown)"
    except ImportError:
        return False, f"{package_name} not installed"

def check_system() -> Dict[str, str]:
    """Gather system information."""
    return {
        'OS': platform.system(),
        'OS Version': platform.version(),
        'Machine': platform.machine(),
        'Processor': platform.processor(),
    }

def check_gpu() -> Dict[str, str]:
    """Check GPU availability and information."""
    gpu_info = {}
    
    try:
        import torch
        gpu_info['PyTorch GPU Available'] = torch.cuda.is_available()
        if gpu_info['PyTorch GPU Available']:
            gpu_info['PyTorch GPU Count'] = torch.cuda.device_count()
            gpu_info['PyTorch GPU Name'] = torch.cuda.get_device_name(0)
    except ImportError:
        gpu_info['PyTorch'] = 'Not available'
    
    try:
        import tensorflow as tf
        gpu_info['TensorFlow GPU Available'] = tf.config.list_physical_devices('GPU') != []
        if gpu_info['TensorFlow GPU Available']:
            gpu_info['TensorFlow GPU Devices'] = [d.name for d in tf.config.list_physical_devices('GPU')]
    except ImportError:
        gpu_info['TensorFlow'] = 'Not available'
    
    return gpu_info

def setup_console_encoding():
    """Set up console encoding to support special characters."""
    import sys
    import codecs
    
    if sys.platform == 'win32':
        # On Windows, set the console to UTF-8 mode
        sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
        sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')

def main():
    """Run all checks and display results."""
    setup_console_encoding()
    
    # Use ASCII characters for better Windows compatibility
    CHECK = '[OK]'
    CROSS = '[X]'
    
    print("=" * 80)
    print("Speech Emotion Recognition - Installation Checker")
    print("=" * 80)
    
    # System information
    print("\n[System Information]")
    for key, value in check_system().items():
        print(f"{key}: {value}")
    
    # Python version
    py_ok, py_msg = check_python_version()
    print(f"\n[Python]\n{CHECK if py_ok else CROSS} {py_msg}")
    
    # GPU information
    print("\n[GPU Information]")
    gpu_info = check_gpu()
    for key, value in gpu_info.items():
        print(f"{key}: {value}")
    
    # Package information
    print("\n[Required Packages]")
    all_ok = True
    for pkg, (import_name, version) in sorted(REQUIRED_PACKAGES.items()):
        ok, msg = check_package(pkg, import_name, version)
        print(f"{CHECK if ok else CROSS} {msg}")
        all_ok = all_ok and ok
    
    # Additional checks
    print("\n[Additional Checks]")
    
    # Check for NLTK data
    try:
        import nltk
        try:
            nltk.data.find('tokenizers/punkt')
            print(f"{CHECK} NLTK punkt data")
        except LookupError:
            print(f"{CROSS} NLTK punkt data (run 'python -m nltk.downloader punkt')")
            all_ok = False
    except ImportError:
        pass
    
    # Check for spaCy model
    try:
        import spacy
        try:
            spacy.load('en_core_web_sm')
            print(f"{CHECK} spaCy English model")
        except OSError:
            print(f"{CROSS} spaCy English model (run 'python -m spacy download en_core_web_sm')")
            all_ok = False
    except ImportError:
        pass
    
    # Summary
    print("\n" + "=" * 80)
    if all_ok and py_ok:
        print("[SUCCESS] All checks passed! You're ready to run the application.")
        print("To start the application, run: streamlit run app.py")
    else:
        print("[WARNING] Some checks failed. Please install the missing dependencies.")
        print("You can install all dependencies using: pip install -r requirements_unified.txt")
    
    print("=" * 80)

if __name__ == "__main__":
    main()
