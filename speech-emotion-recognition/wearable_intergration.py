import requests
from config import Config
from key_manager import key_manager

class WearableIntegration:
    def __init__(self):
        self.fitbit_keys = {
            'client_id': Config.FITBIT_CLIENT_ID,
            'client_secret': Config.FITBIT_CLIENT_SECRET
        }
        self.authenticated = False
        self.access_token = None
    
    def authenticate_fitbit(self):
        """Authenticate with Fitbit API"""
        if not all([self.fitbit_keys['client_id'], self.fitbit_keys['client_secret']]):
            raise ValueError("Fitbit credentials not configured")
        
        # Authentication logic here
        auth_url = "https://api.fitbit.com/oauth2/token"
        headers = {
            'Authorization': f"Basic {self._encode_credentials()}",
            'Content-Type': 'application/x-www-form-urlencoded'
        }
        
        data = {
            'grant_type': 'client_credentials',
            'scope': 'heartrate activity sleep'
        }
        
        try:
            response = requests.post(auth_url, headers=headers, data=data)
            response.raise_for_status()
            auth_data = response.json()
            self.access_token = auth_data['access_token']
            self.authenticated = True
            return True
        except Exception as e:
            print(f"Fitbit authentication failed: {e}")
            return False
    
    def _encode_credentials(self):
        """Encode credentials for Basic Auth"""
        import base64
        credentials = f"{self.fitbit_keys['client_id']}:{self.fitbit_keys['client_secret']}"
        return base64.b64encode(credentials.encode()).decode()
    
    def get_heart_rate_data(self, date='today', period='1d'):
        """Get heart rate data from Fitbit"""
        if not self.authenticated:
            if not self.authenticate_fitbit():
                return None
        
        url = f"https://api.fitbit.com/1/user/-/activities/heart/date/{date}/{period}.json"
        headers = {'Authorization': f'Bearer {self.access_token}'}
        
        try:
            response = requests.get(url, headers=headers)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            print(f"Error fetching heart rate data: {e}")
            return None