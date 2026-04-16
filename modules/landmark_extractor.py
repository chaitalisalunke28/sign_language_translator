import cv2
import numpy as np
import mediapipe as mp

class LandmarkExtractor:
    def __init__(self, static_image_mode=False, min_detection_confidence=0.5, min_tracking_confidence=0.5):
        self.mp_holistic = mp.solutions.holistic
        self.mp_drawing = mp.solutions.drawing_utils
        self.holistic = self.mp_holistic.Holistic(
            static_image_mode=static_image_mode,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )

    def extract_landmarks(self, image):
        """
        Extracts 225 landmarks from the image.
        Left Hand (21) + Right Hand (21) + Pose (33) = 75.
        Each landmark has x, y, z making it 225 total features.
        (Facial landmarks are explicitly dropped to prevent noise).
        """
        # Convert the BGR image to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False
        
        # Make detection
        results = self.holistic.process(image_rgb)
        
        # MediaPipe Face has 468 landmarks
        if results.face_landmarks:
            face = np.array([[res.x, res.y, res.z] for res in results.face_landmarks.landmark]).flatten()
        else:
            face = np.zeros(468 * 3)
            
        # --- NORMALIZATION LOGIC ---
        # MediaPipe returns absolute coordinates based on screen position.
        # This causes catastrophic failure if the user sits slightly left/right/back from training.
        # We must Center and Normalize the coordinates relative to their own root points.
        
        # 1. Pose Normalization (Centered on Nose: landmark 0)
        if results.pose_landmarks:
            pose_points = np.array([[res.x, res.y, res.z] for res in results.pose_landmarks.landmark])
            # Center around nose
            nose = pose_points[0]
            pose_points = pose_points - nose
            pose = pose_points.flatten()
        else:
            pose = np.zeros(33 * 3)

        # 2. Left Hand Normalization (Centered on Wrist: landmark 0)
        if results.left_hand_landmarks:
            lh_points = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark])
            wrist = lh_points[0]
            lh_points = lh_points - wrist
            lh = lh_points.flatten()
        else:
            lh = np.zeros(21 * 3)
            
        # 3. Right Hand Normalization (Centered on Wrist: landmark 0)
        if results.right_hand_landmarks:
            rh_points = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark])
            wrist = rh_points[0]
            rh_points = rh_points - wrist
            rh = rh_points.flatten()
        else:
            rh = np.zeros(21 * 3)
            
        # Concatenate into one flattened array (No face!)
        features = np.concatenate([lh, rh, pose])
        
        return features, results

    def draw_landmarks(self, image, results):
        """
        Draws the detected landmarks directly onto the image.
        """
        # Draw face landmarks
        if results.face_landmarks:
            self.mp_drawing.draw_landmarks(
                image, results.face_landmarks, self.mp_holistic.FACEMESH_TESSELATION,
                self.mp_drawing.DrawingSpec(color=(80,110,10), thickness=1, circle_radius=1),
                self.mp_drawing.DrawingSpec(color=(80,256,121), thickness=1, circle_radius=1)
            )
            
        # Draw pose connections
        if results.pose_landmarks:
            self.mp_drawing.draw_landmarks(
                image, results.pose_landmarks, self.mp_holistic.POSE_CONNECTIONS,
                self.mp_drawing.DrawingSpec(color=(80,22,10), thickness=2, circle_radius=4),
                self.mp_drawing.DrawingSpec(color=(80,44,121), thickness=2, circle_radius=2)
            )
            
        # Draw left hand connections
        if results.left_hand_landmarks:
            self.mp_drawing.draw_landmarks(
                image, results.left_hand_landmarks, self.mp_holistic.HAND_CONNECTIONS,
                self.mp_drawing.DrawingSpec(color=(121,22,76), thickness=2, circle_radius=4),
                self.mp_drawing.DrawingSpec(color=(121,44,250), thickness=2, circle_radius=2)
            )
            
        # Draw right hand connections
        if results.right_hand_landmarks:
            self.mp_drawing.draw_landmarks(
                image, results.right_hand_landmarks, self.mp_holistic.HAND_CONNECTIONS,
                self.mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=4),
                self.mp_drawing.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2)
            )
        
        return image

if __name__ == "__main__":
    cap = cv2.VideoCapture(0)
    extractor = LandmarkExtractor()
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        features, results = extractor.extract_landmarks(frame)
        frame = extractor.draw_landmarks(frame, results)
        
        cv2.imshow('Landmark Extractor Test', frame)
        
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()
