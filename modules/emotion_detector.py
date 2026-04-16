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


class EmotionDetector:
    """
    Runtime wrapper used by the realtime pipeline.

    Provides a simple `detect_emotion` API that returns
    capitalized labels expected by the TTS engine:
    Neutral / Happy / Serious / Question.
    """

    def __init__(self) -> None:
        # Placeholder for future use (e.g. loading a trained EmotionModel).
        self._model: Optional[EmotionModel] = None

    def detect_emotion(self, face_features: np.ndarray) -> str:
        """
        Detect emotion from flattened face landmark coordinates.
        """
        if self._model is not None:
            label = self._model.predict(face_features)
        else:
            label = simple_heuristic_emotion(face_features)

        # Map lowercase labels to the capitalized ones used elsewhere.
        mapping = {
            "neutral": "Neutral",
            "happy": "Happy",
            "serious": "Serious",
            "question": "Question",
        }
        return mapping.get(label, "Neutral")


