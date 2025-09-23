
import os

# Check current directory
print("Current working directory:", os.getcwd())
print("\nContents of current directory:")
for item in os.listdir('.'):
    print(f"  - {item}")

# Check if CREMA-D exists
if os.path.exists("CREMA-D"):
    print("\nContents of CREMA-D folder:")
    for item in os.listdir("CREMA-D"):
        print(f"  - {item}")
else:
    print("\nCREMA-D folder does not exist in current directory!")
    
# Check one level up
parent_dir = os.path.dirname(os.getcwd())
print(f"\nContents of parent directory ({parent_dir}):")
try:
    for item in os.listdir(parent_dir):
        print(f"  - {item}")
except:
    print("Cannot access parent directory")
