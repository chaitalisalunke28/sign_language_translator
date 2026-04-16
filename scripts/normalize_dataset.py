import os
import sys
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from modules.config import DATASET_PATH, SIGNS

def normalize_existing_dataset():
    """
    Since we changed landmark_extractor to center the coordinates around the nose/wrist,
    all previously recorded 362 absolute sequences in dataset/ are now mathematically invalid
    for training. This script loads those absolute files, normalizes them using the exact
    same logic, and overwrites them so the user doesn't have to re-record everything.
    """
    normalized_count = 0
    for sign in SIGNS:
        sign_dir = os.path.join(DATASET_PATH, sign)
        if not os.path.isdir(sign_dir):
            continue
            
        for file in os.listdir(sign_dir):
            if file.endswith('.npy'):
                filepath = os.path.join(sign_dir, file)
                seq = np.load(filepath)
                
                # We expect shape (30, 225) here.
                if seq.shape != (30, 225):
                    continue
                
                normalized_seq = np.zeros_like(seq)
                
                # Normalize frame by frame (30 frames)
                for i in range(30):
                    frame_features = seq[i]
                    
                    # Original slice indices:
                    # LH: 0 to 63 (21*3)
                    # RH: 63 to 126 (21*3)
                    # Pose: 126 to 225 (33*3)
                    
                    lh = frame_features[0:63].reshape(21, 3)
                    rh = frame_features[63:126].reshape(21, 3)
                    pose = frame_features[126:225].reshape(33, 3)
                    
                    # 1. Normalize Left Hand (if not all zeros)
                    if np.any(lh):
                        wrist_lh = lh[0]
                        lh = lh - wrist_lh
                        
                    # 2. Normalize Right Hand
                    if np.any(rh):
                        wrist_rh = rh[0]
                        rh = rh - wrist_rh
                        
                    # 3. Normalize Pose
                    if np.any(pose):
                        nose = pose[0]
                        pose = pose - nose
                        
                    # Reconstruct flattened frame
                    frame_norm = np.concatenate([lh.flatten(), rh.flatten(), pose.flatten()])
                    normalized_seq[i] = frame_norm
                    
                np.save(filepath, normalized_seq)
                normalized_count += 1
                
    print(f"Successfully normalized {normalized_count} absolute sequences to root-centered spacing!")

if __name__ == '__main__':
    normalize_existing_dataset()
