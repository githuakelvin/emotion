from functools import wraps

# Create a shared error_handler.py module
class EmotionAnalysisError(Exception):
    """Base exception for emotion analysis errors"""
    pass

class ModelLoadError(EmotionAnalysisError):
    """Raised when a model fails to load"""
    pass

class ProcessingError(EmotionAnalysisError):
    """Raised when data processing fails"""
    pass

def handle_analysis_errors(func):
    """Decorator to handle errors consistently across modules"""
    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except EmotionAnalysisError as e:
            print(f"Controlled error in {func.__name__}: {e}")
            return None
        except Exception as e:
            print(f"Unexpected error in {func.__name__}: {e}")
            return None
    return wrapper