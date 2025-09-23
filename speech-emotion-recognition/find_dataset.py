
import os
import fnmatch

def find_crema_dataset():
    """Search for CREMA-D dataset in common locations"""
    print("Searching for CREMA-D dataset...")
    
    # Common locations to search
    search_paths = [
        os.getcwd(),  # Current directory
        os.path.join(os.getcwd(), ".."),  # Parent directory
        r"E:\\",       # E drive root
        r"C:\\",       # C drive root
        r"D:\\",       # D drive root
        os.path.expanduser("~\\Downloads"),  # Downloads folder
        os.path.expanduser("~\\Desktop"),    # Desktop
    ]
    
    # Common CREMA-D directory names
    possible_names = [
        "CREMA-D",
        "CREMA-D-master",
        "AudioWAV",
        "AudioWAV-master"
    ]
    
    def check_for_wav_files(directory):
        """Check if directory contains WAV files"""
        try:
            for root, _, files in os.walk(directory):
                for file in files:
                    if file.lower().endswith('.wav'):
                        return True
        except Exception as e:
            print(f"Error checking {directory}: {e}")
        return False
    
    print("Searching in the following locations:")
    for path in search_paths:
        print(f"- {path}")
        
        # Skip non-existent paths
        if not os.path.exists(path):
            continue
            
        # Check for exact matches first
        for name in possible_names:
            test_path = os.path.join(path, name)
            if os.path.exists(test_path) and check_for_wav_files(test_path):
                print(f"\nFound CREMA-D dataset at: {test_path}")
                # Count WAV files
                wav_files = [f for f in os.listdir(test_path) if f.lower().endswith('.wav')]
                print(f"Found {len(wav_files)} WAV files in the directory")
                return test_path
                
        # If no exact match, search recursively
        try:
            for root, dirs, _ in os.walk(path):
                for dir_name in dirs:
                    if any(name.lower() in dir_name.lower() for name in possible_names):
                        full_path = os.path.join(root, dir_name)
                        if check_for_wav_files(full_path):
                            print(f"\nFound CREMA-D dataset at: {full_path}")
                            # Count WAV files
                            wav_files = [f for f in os.listdir(full_path) if f.lower().endswith('.wav')]
                            print(f"Found {len(wav_files)} WAV files in the directory")
                            return full_path
        except Exception as e:
            print(f"Error searching in {path}: {e}")
            continue
    
    print("\nCould not find CREMA-D dataset in any of the searched locations.")
    print("Please download the dataset from: https://www.kaggle.com/datasets/ejlok1/cremad")
    print("Extract it to a known location and run this script again.")
    return None
    
    print("[ERROR] CREMA-D dataset not found in common locations")
    return None

# Run the search
data_path = find_crema_dataset()

if data_path:
    print(f"\n[FOUND] Use this path in your code:")
    print(f'data_path = r"{data_path}"')
else:
    print("[ERROR] Could not find CREMA-D dataset.")
    print("Please make sure you've downloaded and extracted it.")