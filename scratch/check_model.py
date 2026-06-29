import os
import sys
import numpy as np
import torch

# Add root folder to python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.config import DATASET_PATH, SIGNS, NUM_CLASSES, FEATURE_SIZE
from modules.sign_classifier import SignClassifier

def check_model():
    X_path = os.path.join(DATASET_PATH, 'X.npy')
    y_path = os.path.join(DATASET_PATH, 'y.npy')
    model_path = os.path.join(os.path.dirname(DATASET_PATH), 'models', 'sign_classifier.pth')
    
    print(f"X_path: {X_path}")
    print(f"y_path: {y_path}")
    print(f"model_path: {model_path}")
    
    if not os.path.exists(X_path) or not os.path.exists(y_path):
        print("X.npy or y.npy not found!")
        return
        
    X = np.load(X_path)
    y = np.load(y_path)
    print(f"Loaded X shape: {X.shape}, y shape: {y.shape}")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SignClassifier(input_size=FEATURE_SIZE, num_classes=NUM_CLASSES)
    
    if not os.path.exists(model_path):
        print("Model file not found!")
        return
        
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    
    correct = 0
    total = len(X)
    
    active_signs_indices = [i for i, sign in enumerate(SIGNS) if os.path.isdir(os.path.join(DATASET_PATH, sign))]
    print(f"Active signs in dataset directory: {len(active_signs_indices)}: {[SIGNS[i] for i in active_signs_indices]}")
    
    predictions = []
    with torch.no_grad():
        for i in range(total):
            x_sample = torch.FloatTensor(X[i]).unsqueeze(0).to(device)
            output = model(x_sample)
            
            # Apply logit-level masking
            mask = torch.full_like(output, -1e9)
            mask[0, active_signs_indices] = 0.0
            masked_output = output + mask
            
            probabilities = torch.nn.functional.softmax(masked_output, dim=1)
            pred = torch.argmax(probabilities, dim=1).item()
            conf = probabilities[0][pred].item()
            
            predictions.append((y[i], pred, conf))
            if pred == y[i]:
                correct += 1
                
    accuracy = (correct / total) * 100 if total > 0 else 0
    print(f"Overall dataset prediction accuracy: {accuracy:.2f}% ({correct}/{total})")
    
    # Print detail of misclassifications or some correct predictions
    print("\nSample predictions (first 20 samples):")
    for idx, (act, pr, cn) in enumerate(predictions[:20]):
        print(f"Sample {idx:02d}: Actual = {SIGNS[act]:<10} | Predicted = {SIGNS[pr]:<10} | Conf = {cn:.4f}")

if __name__ == "__main__":
    check_model()
