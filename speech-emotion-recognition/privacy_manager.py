"""
Privacy Manager Module

This module handles data privacy and security for the application.
"""
import hashlib
import json
from datetime import datetime, timedelta
from typing import Dict, Any, Optional, List
import os
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PrivacyManager:
    """Manages data privacy and security for the application."""
    
    def __init__(self, data_retention_days: int = 30, anonymize_data: bool = True):
        """
        Initialize the privacy manager.
        
        Args:
            data_retention_days: Number of days to retain data before automatic deletion
            anonymize_data: Whether to anonymize data by default
        """
        self.data_retention_days = data_retention_days
        self.anonymize_data = anonymize_data
        self.sensitive_fields = [
            'name', 'email', 'phone', 'address', 'ip_address', 
            'device_id', 'user_id', 'session_id'
        ]
        logger.info("Privacy Manager initialized")
    
    def anonymize(self, data: Dict[str, Any], fields: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Anonymize sensitive data by hashing specified fields.
        
        Args:
            data: The data dictionary to anonymize
            fields: List of fields to anonymize (defaults to sensitive_fields)
            
        Returns:
            Anonymized data dictionary
        """
        if not self.anonymize_data:
            return data
            
        if fields is None:
            fields = self.sensitive_fields
            
        anonymized = data.copy()
        
        for field in fields:
            if field in anonymized and anonymized[field]:
                anonymized[field] = self._hash_data(anonymized[field])
                
        return anonymized
    
    def _hash_data(self, data: Any) -> str:
        """Hash the given data using SHA-256."""
        if isinstance(data, (dict, list)):
            data = json.dumps(data, sort_keys=True)
        
        return hashlib.sha256(str(data).encode()).hexdigest()
    
    def should_retain(self, timestamp: datetime) -> bool:
        """
        Check if data with the given timestamp should be retained.
        
        Args:
            timestamp: The timestamp of the data
            
        Returns:
            True if the data should be retained, False otherwise
        """
        if not timestamp:
            return False
            
        retention_cutoff = datetime.now() - timedelta(days=self.data_retention_days)
        return timestamp >= retention_cutoff
    
    def clean_old_data(self, data_list: List[Dict[str, Any]], 
                      timestamp_field: str = 'timestamp') -> List[Dict[str, Any]]:
        """
        Remove data older than the retention period.
        
        Args:
            data_list: List of data dictionaries
            timestamp_field: Field containing the timestamp
            
        Returns:
            Filtered list with only recent data
        """
        return [
            item for item in data_list 
            if self.should_retain(item.get(timestamp_field))
        ]
    
    def get_data_retention_summary(self) -> Dict[str, Any]:
        """
        Get a summary of the current data retention settings.
        
        Returns:
            Dictionary with data retention information
        """
        return {
            'data_retention_days': self.data_retention_days,
            'anonymize_data': self.anonymize_data,
            'sensitive_fields': self.sensitive_fields,
            'retention_cutoff_date': (datetime.now() - timedelta(days=self.data_retention_days)).strftime('%Y-%m-%d')
        }
    
    def audit_data_access(self, user_id: str, action: str, resource: str) -> Dict[str, str]:
        """
        Log and audit data access.
        
        Args:
            user_id: ID of the user accessing the data
            action: The action performed (e.g., 'read', 'update', 'delete')
            resource: The resource being accessed
            
        Returns:
            Audit log entry
        """
        log_entry = {
            'timestamp': datetime.utcnow().isoformat(),
            'user_id': user_id,
            'action': action,
            'resource': resource,
            'status': 'success'
        }
        
        logger.info(f"Data access: {json.dumps(log_entry)}")
        return log_entry

# Example usage
if __name__ == "__main__":
    # Initialize the privacy manager
    privacy = PrivacyManager(data_retention_days=30)
    
    # Example data
    user_data = {
        'user_id': 'user123',
        'name': 'John Doe',
        'email': 'john@example.com',
        'age': 30,
        'emotion': 'happy',
        'timestamp': datetime.utcnow()
    }
    
    # Anonymize the data
    anonymized = privacy.anonymize(user_data)
    print("Original data:", user_data)
    print("Anonymized data:", anonymized)
    
    # Check data retention
    old_data = {'timestamp': datetime.utcnow() - timedelta(days=31)}
    print(f"Should retain old data? {privacy.should_retain(old_data['timestamp'])}")
