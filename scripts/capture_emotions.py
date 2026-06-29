import cv2
import os
import sys
import time
import numpy as np

# Add parent directory to the path so we can import 'modules'
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.landmark_extractor import LandmarkExtractor

EMOTIONS = ["neutral", "happy", "serious", "question"]
DATASET_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dataset", "emotions")

def draw_bordered_frame(frame, text, border_color, progress_pct=0.0):
    """Draws a beautiful thick colored border and status overlays onto the frame."""
    h, w, _ = frame.shape
    border_thickness = 10
    
    cv2.rectangle(frame, (0, 0), (w, h), border_color, border_thickness)
    
    # Header bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 80), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    
    cv2.putText(frame, text, (25, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    
    if progress_pct > 0.0:
        bar_w = int((w - 50) * progress_pct)
        cv2.rectangle(frame, (25, h - 25), (25 + bar_w, h - 15), border_color, -1)
        
    return frame

def get_normalized_face(results):
    """
    Extracts face mesh landmarks (468 points), centers them around the nose (landmark 0),
    and scales them by face bounding-box height (distance between landmark 10 and 152).
    """
    if not results.face_landmarks:
        return None
        
    face_points = np.array([[res.x, res.y, res.z] for res in results.face_landmarks.landmark])
    
    # 1. Centering around nose (index 0)
    nose = face_points[0]
    face_points = face_points - nose
    
    # 2. Scaling by vertical height of the face bounding box
    # Top of head is index 10, chin bottom is index 152
    top_head = face_points[10]
    chin = face_points[152]
    face_height = np.linalg.norm(top_head - chin)
    
    if face_height > 0.001:
        face_points = face_points / face_height
        
    return face_points.flatten()

def collect_emotions():
    print(f"\n==============================================")
    print(f"ML Emotion Tracking Dataset Capture Wizard")
    print(f"==============================================")
    print(f"We will record 4 expressions: Neutral, Happy, Serious, Question.")
    print(f"For each expression, you will show the expression continuously")
    print(f"for 5 seconds while coordinates are captured.")
    print(f"Press 's' ONCE in the camera window to initiate.")
    print(f"==============================================\n")
    
    cap = cv2.VideoCapture(0)
    extractor = LandmarkExtractor()
    os.makedirs(DATASET_DIR, exist_ok=True)
    
    loop_started = False
    
    while not loop_started:
        ret, frame = cap.read()
        if not ret:
            print("Error: Webcam not found or failed to read.")
            break
            
        frame = cv2.flip(frame, 1)
        features, results = extractor.extract_landmarks(frame)
        frame = extractor.draw_landmarks(frame, results)
        
        frame = draw_bordered_frame(frame, "Emotion Capture Wizard | Press 'S' to Start", (0, 255, 0))
        cv2.imshow('ML Emotion Capture Wizard', frame)
        
        key = cv2.waitKey(10) & 0xFF
        if key == ord('s'):
            loop_started = True
        elif key == ord('q'):
            cap.release()
            cv2.destroyAllWindows()
            return

    print("Hands-free wizard started! Relax your face to start...")
    time.sleep(1.0)
    
    for emotion in EMOTIONS:
        print(f"\n--- Recording expression: {emotion.upper()} ---")
        time.sleep(1.0)
        
        # 1. Prep countdown
        countdown_start = time.time()
        while time.time() - countdown_start < 2.0:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            features, results = extractor.extract_landmarks(frame)
            frame = extractor.draw_landmarks(frame, results)
            
            elapsed = time.time() - countdown_start
            remaining = 2.0 - elapsed
            
            text = f"Show expression: {emotion.upper()} | Get ready in: {int(remaining) + 1}s"
            frame = draw_bordered_frame(frame, text, (0, 255, 255), progress_pct=remaining / 2.0)
            cv2.imshow('ML Emotion Capture Wizard', frame)
            
            if cv2.waitKey(10) & 0xFF == ord('q'):
                print("Aborted.")
                cap.release()
                cv2.destroyAllWindows()
                return

        # 2. Capture session
        captured_vectors = []
        capture_start = time.time()
        
        while time.time() - capture_start < 5.0:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            features, results = extractor.extract_landmarks(frame)
            frame = extractor.draw_landmarks(frame, results)
            
            elapsed = time.time() - capture_start
            progress = elapsed / 5.0
            
            face_vec = get_normalized_face(results)
            if face_vec is not None:
                captured_vectors.append(face_vec)
                text = f"● CAPTURING {emotion.upper()} ({len(captured_vectors)} frames)..."
                border_color = (0, 0, 255) # Red active
            else:
                text = f"⚠ FACE NOT TRACKED! Adjust position!"
                border_color = (0, 165, 255) # Orange warning
                
            frame = draw_bordered_frame(frame, text, border_color, progress_pct=progress)
            cv2.imshow('ML Emotion Capture Wizard', frame)
            
            cv2.waitKey(10)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("Aborted.")
                cap.release()
                cv2.destroyAllWindows()
                return

        if len(captured_vectors) < 50:
            print(f"Error: Face was not tracked enough times during capture. Please retake {emotion}.")
            cap.release()
            cv2.destroyAllWindows()
            return
            
        # Save array
        save_path = os.path.join(DATASET_DIR, f"{emotion}.npy")
        np.save(save_path, np.array(captured_vectors))
        print(f"  [SAVED] Collected {len(captured_vectors)} frames for {emotion} in {save_path}")

        # Brief rest pause
        rest_start = time.time()
        while time.time() - rest_start < 1.5:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            features, results = extractor.extract_landmarks(frame)
            frame = extractor.draw_landmarks(frame, results)
            
            text = f"Saved {emotion.upper()}! Relaxing face mesh..."
            frame = draw_bordered_frame(frame, text, (255, 100, 0), progress_pct=1.0 - ((1.5 - (time.time() - rest_start)) / 1.5))
            cv2.imshow('ML Emotion Capture Wizard', frame)
            cv2.waitKey(10)

    print(f"\n==============================================")
    print(f"[SUCCESS] ML Emotion dataset collection completed!")
    print(f"Saved arrays to: {DATASET_DIR}/")
    print(f"Run 'python scripts/train_emotion_model.py' to fit the model.")
    print(f"==============================================\n")
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    collect_emotions()
