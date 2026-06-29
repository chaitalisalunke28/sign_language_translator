import os
import sys
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix
import joblib

EMOTIONS = ["neutral", "happy", "serious", "question"]
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "dataset", "emotions")
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "emotion_classifier.joblib")

def train_emotion_model():
    print(f"\n==============================================")
    print(f"ML Emotion Tracking Training Routine")
    print(f"==============================================\n")
    
    # 1. Load coordinates
    X_data = []
    y_data = []
    
    for idx, emotion in enumerate(EMOTIONS):
        file_path = os.path.join(DATASET_DIR, f"{emotion}.npy")
        if not os.path.exists(file_path):
            print(f"Error: Missing data for '{emotion}' at {file_path}")
            print("Please run 'python scripts/capture_emotions.py' first to collect all expressions.")
            return
            
        data = np.load(file_path)
        print(f"Loaded '{emotion.upper()}' dataset with shape: {data.shape}")
        
        X_data.append(data)
        y_data.append(np.ones(len(data)) * idx)
        
    X = np.vstack(X_data)
    y = np.concatenate(y_data).astype(int)
    
    print(f"\nConsolidated dataset shape - X: {X.shape}, y: {y.shape}")
    
    # 2. Split dataset
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print(f"Training set: {X_train.shape}, Test set: {X_test.shape}")
    
    # 3. Create pipeline with standard scaler and SVM (RBF kernel)
    print("\nFitting SVM Classifier (RBF kernel) with standard scaling...")
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', SVC(kernel='rbf', C=1.0, probability=True, random_state=42))
    ])
    
    pipeline.fit(X_train, y_train)
    
    # 4. Evaluation
    train_acc = pipeline.score(X_train, y_train) * 100
    test_acc = pipeline.score(X_test, y_test) * 100
    
    print(f"\nTraining Accuracy: {train_acc:.2f}%")
    print(f"Validation/Test Accuracy: {test_acc:.2f}%")
    
    # Classification Report
    y_pred = pipeline.predict(X_test)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=[e.upper() for e in EMOTIONS]))
    
    # 5. Save model
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"[SUCCESS] Trained emotion model successfully saved to {MODEL_PATH}")
    print("===================================================================\n")

if __name__ == "__main__":
    train_emotion_model()
