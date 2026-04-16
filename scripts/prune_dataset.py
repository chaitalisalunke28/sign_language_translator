import os
import sys
import numpy as np
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from modules.config import DATASET_PATH, SIGNS

def prune_dataset():
    pruned_count = 0
    for sign in SIGNS:
        sign_dir = os.path.join(DATASET_PATH, sign)
        if not os.path.isdir(sign_dir):
            continue
            
        for file in os.listdir(sign_dir):
            if file.endswith('.npy'):
                filepath = os.path.join(sign_dir, file)
                seq = np.load(filepath)
                
                # Check if it's the old 1629 size
                if seq.shape[-1] == 1629:
                    # Slicing off the first 1404 (face) features
                    # Face is [0:1404], Left Hand is [1404:1467], Right Hand is [1467:1530], Pose is [1530:1629]
                    pruned_seq = seq[:, 1404:]
                    np.save(filepath, pruned_seq)
                    pruned_count += 1
                    
    print(f"Successfully pruned {pruned_count} sequence files! New feature size is 225.")

if __name__ == '__main__':
    prune_dataset()
