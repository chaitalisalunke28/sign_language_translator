from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


EMOTIONS: List[str] = ["neutral", "happy", "serious", "question"]


@dataclass
class EmotionModel:
    """
    Optional trainable emotion model scaffold.
    (Not trained by default in this project; provided for extension.)
    """

    scaler: StandardScaler
    clf: LogisticRegression

    def predict(self, face_features: np.ndarray) -> str:
        """
        face_features: 1D array of flattened face landmark coords (length ~ 468*3).
        """
        x = face_features.reshape(1, -1)
        x_scaled = self.scaler.transform(x)
        idx = int(self.clf.predict(x_scaled)[0])
        return EMOTIONS[idx]


def simple_heuristic_emotion(face_features: np.ndarray) -> str:
    """
    Lightweight heuristic emotion estimation from MediaPipe face landmarks.

    Returns one of: neutral / happy / serious / question

    Note: This is intentionally simple and meant as a baseline placeholder.
    """
    if face_features is None or face_features.size < 468 * 3:
        return "neutral"

    pts = face_features.reshape(-1, 3)
    y = pts[:, 1]

    # Face bounding box approximation to normalize distances against
    # Top of head (10), bottom of chin (152)
    face_height = max(float(abs(y[152] - y[10])), 0.001)

    # Rough mouth openness: distance between upper/lower lip landmarks
    # MediaPipe FaceMesh common indices:
    # - 13: upper lip inner
    # - 14: lower lip inner
    upper_lip_idx = 13
    lower_lip_idx = 14
    mouth_open = float(abs(y[upper_lip_idx] - y[lower_lip_idx])) / face_height

    # Rough eyebrow vs eye height:
    # - 65: (approx) eyebrow region
    # - 159: (approx) upper eyelid
    brow_idx = 65
    eye_idx = 159
    brow_delta = float(y[eye_idx] - y[brow_idx]) / face_height

    # Heuristic thresholds (tuned for facial proportions)
    # Note: brow_delta ratio is normally around 0.10 - 0.14
    # Raised eyebrows increase the delta; frowned eyebrows decrease it.
    if mouth_open > 0.1:
        return "happy"
    if brow_delta < 0.09:
        return "serious"
    if brow_delta > 0.16:
        return "question"
    return "neutral"


import os
import joblib

class EmotionDetector:
    """
    Runtime wrapper used by the realtime pipeline.

    Provides a simple `detect_emotion` API that returns
    capitalized labels expected by the TTS engine:
    Neutral / Happy / Serious / Question.
    """

    def __init__(self) -> None:
        self.pipeline = None
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        model_path = os.path.join(base_dir, "models", "emotion_classifier.joblib")
        if os.path.exists(model_path):
            try:
                self.pipeline = joblib.load(model_path)
                print("[EmotionDetector] Loaded trained ML emotion classifier.")
            except Exception as e:
                print(f"[EmotionDetector] Failed to load ML model, falling back to heuristics: {e}")

    def detect_emotion(self, face_features: np.ndarray) -> str:
        """
        Detect emotion from flattened face landmark coordinates.
        """
        if self.pipeline is not None and face_features is not None and face_features.size == 468 * 3:
            try:
                # 1. Coordinate spatial normalization
                face_points = face_features.reshape(468, 3)
                
                # Center around nose (index 0)
                nose = face_points[0]
                face_points = face_points - nose
                
                # Scale by face bounding box vertical height (index 10 to 152)
                top_head = face_points[10]
                chin = face_points[152]
                face_height = np.linalg.norm(top_head - chin)
                
                if face_height > 0.001:
                    face_points = face_points / face_height
                    
                flat_features = face_points.flatten().reshape(1, -1)
                
                # 2. Predict using trained ML model
                pred_idx = int(self.pipeline.predict(flat_features)[0])
                emotions_list = ["Neutral", "Happy", "Serious", "Question"]
                return emotions_list[pred_idx]
            except Exception as e:
                # Silently fail and fall back to heuristics
                pass
                
        # Heuristic fallback
        label = simple_heuristic_emotion(face_features)
        mapping = {
            "neutral": "Neutral",
            "happy": "Happy",
            "serious": "Serious",
            "question": "Question",
        }
        return mapping.get(label, "Neutral")


