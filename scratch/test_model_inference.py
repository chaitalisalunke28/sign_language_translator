import os
import sys
import numpy as np
import torch
import torch.nn as nn

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.config import MODEL_PATH, DATASET_PATH, SIGNS, FEATURE_SIZE, NUM_CLASSES
from modules.sign_classifier import SignClassifier

def main():
    X_path = os.path.join(DATASET_PATH, 'X.npy')
    y_path = os.path.join(DATASET_PATH, 'y.npy')
    
    if not os.path.exists(X_path) or not os.path.exists(y_path):
        print("Error: Dataset X.npy or y.npy not found in dataset folder.")
        return
        
    X = np.load(X_path)
    y = np.load(y_path)
    
    print(f"Loaded dataset shapes - X: {X.shape}, y: {y.shape}")
    
    if len(X) == 0:
        print("Error: Dataset is empty.")
        return
        
    # Initialize model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SignClassifier(input_size=FEATURE_SIZE, num_classes=NUM_CLASSES)
    
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model not found at {MODEL_PATH}")
        return
        
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
        return
        
    model.to(device)
    model.eval()
    
    # Run evaluation on dataset samples
    correct = 0
    total = len(X)
    
    predictions_per_class = {}
    
    with torch.no_grad():
        for i in range(total):
            sample = torch.FloatTensor(X[i]).unsqueeze(0).to(device)
            target = y[i]
            
            output = model(sample)
            probs = torch.nn.functional.softmax(output, dim=1)
            predicted = torch.argmax(probs, dim=1).item()
            confidence = probs[0][predicted].item()
            
            is_correct = (predicted == target)
            if is_correct:
                correct += 1
                
            target_sign = SIGNS[target]
            pred_sign = SIGNS[predicted]
            
            if target_sign not in predictions_per_class:
                predictions_per_class[target_sign] = []
            predictions_per_class[target_sign].append((pred_sign, confidence, is_correct))
            
    print("\n" + "="*50)
    print(f"OVERALL TRAINING DATASET ACCURACY: {100 * correct / total:.2f}% ({correct}/{total})")
    print("="*50)
    
    print("\nPrediction Breakdown per Class:")
    for sign, preds in sorted(predictions_per_class.items()):
        total_samples = len(preds)
        correct_samples = sum([1 for _, _, is_corr in preds if is_corr])
        accuracy = 100 * correct_samples / total_samples
        
        # Get most common prediction
        pred_counts = {}
        for p_sign, _, _ in preds:
            pred_counts[p_sign] = pred_counts.get(p_sign, 0) + 1
        most_common = sorted(pred_counts.items(), key=lambda k: k[1], reverse=True)[0]
        
        print(f"Sign: {sign:<15} | Samples: {total_samples:<3} | Accuracy: {accuracy:.1f}% | Most predicted: {most_common[0]} ({most_common[1]} times)")

if __name__ == "__main__":
    main()
