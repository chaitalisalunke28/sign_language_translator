import os
import numpy as np
from sklearn.model_selection import train_test_split
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from modules.config import DATASET_PATH, SIGNS, SEQUENCE_LENGTH, FEATURE_SIZE

def create_dataset():
    """
    Reads the individual .npy sequence files and packages them into
    X.npy (features) and y.npy (labels) for PyTorch training.
    """
    label_map = {label: num for num, label in enumerate(SIGNS)}
    
    sequences, labels = [], []
    
    print(f"Scanning dataset path: {DATASET_PATH}")
    for action in SIGNS:
        action_path = os.path.join(DATASET_PATH, action)
        if not os.path.exists(action_path):
            print(f"Warning: No data found for {action}")
            continue
            
        # Get all sequence files in action folder
        files = [f for f in os.listdir(action_path) if f.endswith('.npy')]
        for file in files:
            res = np.load(os.path.join(action_path, file))
            # Verify sequence shape
            if res.shape == (SEQUENCE_LENGTH, FEATURE_SIZE):
                sequences.append(res)
                labels.append(label_map[action])
            else:
                print(f"Skipping {file} due to wrong shape: {res.shape}")
                
    X = np.array(sequences)
    y = np.array(labels)
    
    print(f"Dataset shape - X: {X.shape}, y: {y.shape}")
    
    # Optional: We can simply save the full dataset and let the training code split it
    save_dir = os.path.join(os.path.dirname(DATASET_PATH), "dataset")
    os.makedirs(save_dir, exist_ok=True)
    
    np.save(os.path.join(save_dir, 'X.npy'), X)
    np.save(os.path.join(save_dir, 'y.npy'), y)
    print("Saved X.npy and y.npy.")

if __name__ == "__main__":
    # Create configuration file if doesn't exist
    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.py')
    if not os.path.exists(config_path):
        with open(config_path, 'w') as f:
            f.write("import os\n")
            f.write("DATASET_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'dataset')\n")
            f.write("SIGNS = ['HELLO', 'THANKYOU', 'YES', 'NO', 'HELP', 'STOP', 'GO', 'EAT', 'DRINK', 'STORE']\n")
            f.write("SEQUENCE_LENGTH = 30\n")
        print("Created config.py file.")
        
    # Re-import after creation just in case
    import sys
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    create_dataset()
