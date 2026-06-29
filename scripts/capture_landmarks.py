import cv2
import os
import sys
import time
import argparse
import numpy as np

# Add parent directory to the path so we can import 'modules'
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.config import DATASET_PATH, SIGNS, SEQUENCE_LENGTH, NUM_SEQUENCES, FEATURE_SIZE
from modules.landmark_extractor import LandmarkExtractor
from modules.sequence_builder import SequenceBuilder

def get_args():
    parser = argparse.ArgumentParser(description="Hands-free custom sign language dataset collector.")
    parser.add_argument("--label", type=str, default=None, help="The gloss/sign label to record (e.g. HELLO).")
    parser.add_argument("--num_sequences", type=int, default=30, help="Number of sequence recordings to collect (default: 30).")
    parser.add_argument("--prep_delay", type=float, default=1.0, help="Preparation delay in seconds (default: 1.0)")
    parser.add_argument("--rest_delay", type=float, default=0.8, help="Resting transition delay in seconds (default: 0.8)")
    return parser.parse_args()

def draw_bordered_frame(frame, text, border_color, progress_pct=0.0):
    """Draws a beautiful thick colored border and status overlays onto the frame."""
    h, w, _ = frame.shape
    border_thickness = 10
    
    # Draw outer border
    cv2.rectangle(frame, (0, 0), (w, h), border_color, border_thickness)
    
    # Draw semi-transparent header bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 80), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    
    # Draw status text
    cv2.putText(frame, text, (25, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    
    # Draw progress bar at the bottom
    if progress_pct > 0.0:
        bar_w = int((w - 50) * progress_pct)
        cv2.rectangle(frame, (25, h - 25), (25 + bar_w, h - 15), border_color, -1)
        
    return frame

def capture_data():
    args = get_args()
    prep_delay = args.prep_delay
    rest_delay = args.rest_delay
    
    # Vocabulary checking
    target_label = args.label
    if not target_label:
        print("\n--- Available Vocabulary Signs (120 Total) ---")
        for i, s in enumerate(SIGNS):
            print(f"{s:<12}", end="" if (i + 1) % 6 != 0 else "\n")
        print("\n")
        target_label = input("Enter the sign/gloss label you want to record: ").strip().upper()
        
    if not target_label:
        print("Error: No label provided. Exiting.")
        return
        
    target_label = target_label.upper()
    if target_label not in SIGNS:
        print(f"Warning: '{target_label}' is not in the config.py signs list. Adding to custom run...")
        
    num_sequences = args.num_sequences
    print(f"\n==============================================")
    print(f"Starting collection session for sign: {target_label}")
    print(f"Sequences to record: {num_sequences}")
    print(f"Webcam window will open. Position yourself comfortably.")
    print(f"Press 's' ONCE to initiate the hands-free loop.")
    print(f"Press 'q' at any time to abort the session.")
    print(f"==============================================\n")

    cap = cv2.VideoCapture(0)
    extractor = LandmarkExtractor()
    seq_builder = SequenceBuilder(sequence_length=SEQUENCE_LENGTH)
    
    # Session activation flag
    loop_started = False
    
    while not loop_started:
        ret, frame = cap.read()
        if not ret:
            print("Error: Webcam not found or failed to read.")
            break
            
        frame = cv2.flip(frame, 1) # Mirror reflection
        features, results = extractor.extract_landmarks(frame)
        frame = extractor.draw_landmarks(frame, results)
        
        # Display instructions
        frame = draw_bordered_frame(frame, f"Sign: {target_label} | Press 'S' to start hands-free loop", (0, 255, 0))
        cv2.imshow('Custom Dataset Capture', frame)
        
        key = cv2.waitKey(10) & 0xFF
        if key == ord('s'):
            loop_started = True
        elif key == ord('q'):
            cap.release()
            cv2.destroyAllWindows()
            return

    print("Hands-free capture loop initiated! Steady yourself...")
    time.sleep(1.0)
    
    # Rhythmic Hands-Free Auto-Advance Loop
    for seq_idx in range(num_sequences):
        
        # --- PHASE 1: COUNTDOWN / PREPARATION ---
        countdown_start = time.time()
        while time.time() - countdown_start < prep_delay:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            features, results = extractor.extract_landmarks(frame)
            frame = extractor.draw_landmarks(frame, results)
            
            elapsed = time.time() - countdown_start
            remaining = prep_delay - elapsed
            countdown_num = int(remaining) + 1
            
            # Green border for preparation state
            text = f"Sequence {seq_idx + 1}/{num_sequences} | READY IN: {countdown_num}s"
            frame = draw_bordered_frame(frame, text, (0, 255, 100), progress_pct=max(0.0, remaining / prep_delay))
            cv2.imshow('Custom Dataset Capture', frame)
            
            if cv2.waitKey(10) & 0xFF == ord('q'):
                print("Session aborted by user.")
                cap.release()
                cv2.destroyAllWindows()
                return

        # --- PHASE 2: ACTIVE SEQUENCE CAPTURE (2.0 seconds / 30 frames) ---
        seq_builder.clear()
        captured_frames = 0
        
        while captured_frames < SEQUENCE_LENGTH:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            features, results = extractor.extract_landmarks(frame)
            frame = extractor.draw_landmarks(frame, results)
            
            # Append coordinate features
            is_full = seq_builder.add_frame(features)
            captured_frames += 1
            
            # Red flashing border for active recording
            progress = captured_frames / SEQUENCE_LENGTH
            text = f"● RECORDING SEQ {seq_idx + 1}/{num_sequences} ({captured_frames}/{SEQUENCE_LENGTH})"
            frame = draw_bordered_frame(frame, text, (0, 0, 255), progress_pct=progress)
            cv2.imshow('Custom Dataset Capture', frame)
            
            #Rhythmic capture delay to simulate ~15-20 FPS
            cv2.waitKey(20)
            
            if is_full:
                np_seq = seq_builder.get_sequence()
                if np_seq is not None:
                    # Save the sequence
                    save_path = SequenceBuilder.save_sequence(np_seq, target_label, DATASET_PATH, seq_idx)
                    print(f"  [SAVED] Sequence {seq_idx + 1}/{num_sequences} saved to {save_path}")
                break

        # --- PHASE 3: TRANSITION / REPOSITIONING PAUSE ---
        transition_start = time.time()
        while time.time() - transition_start < rest_delay:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            features, results = extractor.extract_landmarks(frame)
            frame = extractor.draw_landmarks(frame, results)
            
            elapsed = time.time() - transition_start
            remaining = rest_delay - elapsed
            
            # Blue border for transitional resting state
            text = f"Sequence {seq_idx + 1} Saved! Reset hands to baseline..."
            frame = draw_bordered_frame(frame, text, (255, 100, 0), progress_pct=max(0.0, 1.0 - (remaining / rest_delay)))
            cv2.imshow('Custom Dataset Capture', frame)
            
            if cv2.waitKey(10) & 0xFF == ord('q'):
                print("Session aborted by user.")
                cap.release()
                cv2.destroyAllWindows()
                return

    # Done!
    print(f"\n[SUCCESS] Custom recording session complete for '{target_label}'!")
    print(f"Recorded {num_sequences} files in {DATASET_PATH}/{target_label}/")
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    capture_data()
