import os
import sys
import json
import urllib.request
import cv2
import numpy as np
import yt_dlp

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.config import DATASET_PATH, SIGNS, SEQUENCE_LENGTH, FEATURE_SIZE
from modules.landmark_extractor import LandmarkExtractor

WLASL_JSON_URL = "https://raw.githubusercontent.com/dxli94/WLASL/master/start_kit/WLASL_v0.3.json"

def download_wlasl_dataset(max_videos_per_sign=8):
    """
    Downloads raw MP4 videos for our target signs from the WLASL dataset, processes them 
    through MediaPipe Holistic to extract coordinate landmarks, scales them exactly to 
    SEQUENCE_LENGTH, and saves them as .npy array files for PyTorch training.
    """
    print("Downloading WLASL Index JSON from GitHub...")
    response = urllib.request.urlopen(WLASL_JSON_URL)
    data = json.loads(response.read().decode('utf-8'))
    
    print("\nInitializing MediaPipe Landmark Extractor for processing...")
    extractor = LandmarkExtractor()
    
    # Filter for our specific dictionary signs
    target_signs = [s.lower() for s in SIGNS]
    
    temp_dir = os.path.join(DATASET_PATH, "temp_downloads")
    os.makedirs(temp_dir, exist_ok=True)
    
    for item in data:
        gloss = item['gloss']
        if gloss.lower() in target_signs:
            action = gloss.upper()
            action_path = os.path.join(DATASET_PATH, action)
            os.makedirs(action_path, exist_ok=True)
            
            print(f"\n[{action}] Tracking down real ASL videos...")
            
            instances = item['instances']
            success_count = 0
            
            for inst in instances:
                if success_count >= max_videos_per_sign:
                    break
                    
                video_url = inst['url']
                video_id = inst['video_id']
                
                out_npy_path = os.path.join(action_path, f"wlasl_{video_id}.npy")
                if os.path.exists(out_npy_path):
                    print(f"  -> Skipping {video_id}, already extracted.")
                    success_count += 1
                    continue
                
                print(f"  -> Downloading {video_url}...")
                
                # Safe YT-DLP Download
                ydl_opts = {
                    'format': 'best[ext=mp4]/bestvideo[ext=mp4]+bestaudio[ext=m4a]/best',
                    'outtmpl': os.path.join(temp_dir, f'{video_id}.%(ext)s'),
                    'quiet': True,
                    'no_warnings': True,
                    'ignoreerrors': True
                }
                
                try:
                    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                        ydl.download([video_url])
                except Exception as e:
                    print(f"     Failed to download: {e}")
                    continue
                    
                video_file = os.path.join(temp_dir, f"{video_id}.mp4")
                if not os.path.exists(video_file):
                    # yt-dlp might have saved with slightly different extension depending on constraints
                    # check all files with prefix
                    found = False
                    for f in os.listdir(temp_dir):
                        if f.startswith(str(video_id)):
                            video_file = os.path.join(temp_dir, f)
                            found = True
                            break
                    if not found:
                        print("     File not available (Link rot / Removed video). Skipping.")
                        continue
                
                print(f"     Extracting Multi-Modal Landmarks from video frames...")
                cap = cv2.VideoCapture(video_file)
                video_frames = []
                
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    # Extract 1629 features per frame safely
                    features, res = extractor.extract_landmarks(frame)
                    video_frames.append(features)
                    
                cap.release()
                os.remove(video_file) # Clean up large mp4 instantly
                
                if len(video_frames) < 10:
                    print("     Video was too short or broken. Skipping.")
                    continue
                
                # Normalize arbitrary length video to exactly `SEQUENCE_LENGTH` frames using linear spacing
                video_frames = np.array(video_frames)
                indices = np.linspace(0, len(video_frames) - 1, SEQUENCE_LENGTH).astype(int)
                padded_sequence = video_frames[indices]
                
                np.save(out_npy_path, padded_sequence)
                print(f"     [SUCCESS] Saved high-quality {action} coordinate sequence -> {out_npy_path}")
                success_count += 1
                
    # Clean up empty temp dir
    try:
        os.rmdir(temp_dir)
    except:
        pass
        
    print("\n--- WLASL Automatic Real Dataset Pipeline Complete! ---")
    print("Run `python scripts/create_dataset.py` to compile the arrays for training.")

if __name__ == "__main__":
    download_wlasl_dataset()
