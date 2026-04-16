import os
import sys
import numpy as np

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.config import DATASET_PATH, SIGNS, SEQUENCE_LENGTH, NUM_SEQUENCES, FEATURE_SIZE

def generate_synthetic_data():
    """
    Creates randomized dummy NumPy arrays for all signs so the model can be 
    tested end-to-end without requiring manual webcam collection.
    """
    if not os.path.exists(DATASET_PATH):
        os.makedirs(DATASET_PATH)
        
    print(f"Generating synthetic structured data for {len(SIGNS)} signs...")
    
    for action_idx, action in enumerate(SIGNS):
        action_path = os.path.join(DATASET_PATH, action)
        os.makedirs(action_path, exist_ok=True)
        
        # Create 'NUM_SEQUENCES' (e.g. 30) fake videos for this sign
        for sequence in range(NUM_SEQUENCES):
            # To make the model actually "learn" something, we generate a specific 
            # mathematical pattern for each sign, rather than pure noise.
            
            # Base pattern specific to this sign
            base_pattern = np.ones((SEQUENCE_LENGTH, FEATURE_SIZE)) * (action_idx * 0.1)
            
            # Add some random noise to simulate human variance
            noise = np.random.normal(0, 0.05, (SEQUENCE_LENGTH, FEATURE_SIZE))
            
            synthetic_sequence = base_pattern + noise
            
            # Save it
            file_path = os.path.join(action_path, f"sequence_{sequence}.npy")
            np.save(file_path, synthetic_sequence)
            
        print(f"Generated {NUM_SEQUENCES} synthetic sequences for '{action}'.")
        
    print(f"\nSuccessfully generated mock dataset at: {DATASET_PATH}")
    print("Run `create_dataset.py` next to package it for training!")

if __name__ == "__main__":
    generate_synthetic_data()
