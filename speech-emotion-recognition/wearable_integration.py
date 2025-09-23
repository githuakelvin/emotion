"""
Wearable Integration Module

This module provides integration with wearable devices for collecting physiological data.
It includes mock implementations for testing purposes.
"""
from typing import Dict, Optional, List, Any
import random
import time
from enum import Enum
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class WearableType(Enum):
    """Supported wearable device types."""
    FITBIT = "fitbit"
    APPLE_WATCH = "apple_watch"
    GARMIN = "garmin"
    MOCK = "mock"  # For testing without actual hardware

class WearableData:
    """Class to hold wearable device data."""
    def __init__(self):
        self.heart_rate = 0.0  # BPM
        self.heart_rate_variability = 0.0  # ms
        self.gsr = 0.0  # Galvanic Skin Response (microsiemens)
        self.skin_temperature = 0.0  # Celsius
        self.timestamp = time.time()
        self.steps = 0
        self.calories = 0
        self.battery_level = 100  # Percentage

    def to_dict(self) -> Dict[str, Any]:
        """Convert data to dictionary format."""
        return {
            'heart_rate': self.heart_rate,
            'heart_rate_variability': self.heart_rate_variability,
            'gsr': self.gsr,
            'skin_temperature': self.skin_temperature,
            'timestamp': self.timestamp,
            'steps': self.steps,
            'calories': self.calories,
            'battery_level': self.battery_level
        }

class WearableIntegration:
    """Main class for wearable device integration."""
    
    def __init__(self, device_type: WearableType = WearableType.MOCK):
        """
        Initialize the wearable integration.
        
        Args:
            device_type: Type of wearable device to connect to
        """
        self.device_type = device_type
        self.connected = False
        self.data = WearableData()
        self.callbacks = []
        logger.info(f"Initialized {device_type.value.upper()} integration")
    
    def connect(self) -> bool:
        """Connect to the wearable device."""
        if self.connected:
            logger.warning("Already connected to device")
            return True
            
        try:
            # Simulate connection delay
            time.sleep(1)
            self.connected = True
            logger.info(f"Successfully connected to {self.device_type.value.upper()}")
            return True
        except Exception as e:
            logger.error(f"Failed to connect to {self.device_type.value.upper()}: {str(e)}")
            self.connected = False
            return False
    
    def disconnect(self) -> None:
        """Disconnect from the wearable device."""
        if not self.connected:
            return
            
        self.connected = False
        logger.info(f"Disconnected from {self.device_type.value.upper()}")
    
    def is_connected(self) -> bool:
        """Check if connected to the device."""
        return self.connected
    
    def get_latest_data(self) -> Optional[WearableData]:
        """
        Get the latest data from the wearable device.
        
        Returns:
            WearableData object containing the latest sensor readings
        """
        if not self.connected:
            logger.warning("Not connected to any device")
            return None
            
        # Update with mock data for testing
        self._update_mock_data()
        return self.data
    
    def start_streaming(self, callback=None) -> bool:
        """
        Start streaming data from the device.
        
        Args:
            callback: Function to call with new data
        """
        if not self.connected and not self.connect():
            return False
            
        if callback:
            self.callbacks.append(callback)
            
        logger.info(f"Started streaming from {self.device_type.value.upper()}")
        return True
    
    def stop_streaming(self) -> None:
        """Stop streaming data from the device."""
        self.callbacks = []
        logger.info(f"Stopped streaming from {self.device_type.value.upper()}")
    
    def _update_mock_data(self) -> None:
        """Generate mock sensor data for testing."""
        if not self.connected:
            return
            
        # Update data with small random variations
        self.data.heart_rate = max(60, min(100, self.data.heart_rate + random.uniform(-2, 2)))
        self.data.heart_rate_variability = max(20, min(100, self.data.heart_rate_variability + random.uniform(-1, 1)))
        self.data.gsr = max(1, min(50, self.data.gsr + random.uniform(-0.5, 0.5)))
        self.data.skin_temperature = 36.5 + random.uniform(-0.5, 0.5)
        self.data.steps += random.randint(0, 5)
        self.data.calories += random.uniform(0, 1)
        self.data.battery_level = max(0, self.data.battery_level - 0.01)
        self.data.timestamp = time.time()
        
        # Notify callbacks if any
        for callback in self.callbacks:
            try:
                callback(self.data)
            except Exception as e:
                logger.error(f"Error in callback: {str(e)}")

# Example usage
if __name__ == "__main__":
    def data_callback(data):
        print(f"New data received: {data.to_dict()}")
    
    # Create and test the wearable integration
    wearable = WearableIntegration(WearableType.MOCK)
    if wearable.connect():
        print("Connected to wearable device")
        
        # Get a single reading
        data = wearable.get_latest_data()
        if data:
            print(f"Heart rate: {data.heart_rate} BPM")
            print(f"GSR: {data.gsr} µS")
        
        # Test streaming
        wearable.start_streaming(data_callback)
        time.sleep(5)  # Let it stream for 5 seconds
        wearable.stop_streaming()
        
        wearable.disconnect()
    else:
        print("Failed to connect to wearable device")
