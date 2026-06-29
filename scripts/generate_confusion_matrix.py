import os
import sys
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.sign_classifier import SignClassifier
from modules.config import DATASET_PATH, MODEL_PATH, NUM_CLASSES, FEATURE_SIZE, SIGNS

def generate_cm():
    # 1. Check for matplotlib and seaborn
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        print("Error: matplotlib and seaborn must be installed to run this script.")
        print("Please run: pip install matplotlib seaborn")
        return

    # 2. Check dataset and model existence
    X_path = os.path.join(DATASET_PATH, 'X.npy')
    y_path = os.path.join(DATASET_PATH, 'y.npy')
    
    if not os.path.exists(X_path) or not os.path.exists(y_path):
        print(f"Error: Dataset files not found at {DATASET_PATH}. Please run create_dataset.py first.")
        return
        
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Trained model not found at {MODEL_PATH}. Please train the model first.")
        return

    # 3. Load dataset and split to get the validation set
    X = np.load(X_path)
    y = np.load(y_path)
    print(f"Loaded dataset: X.shape={X.shape}, y.shape={y.shape}")
    
    # Use exact same split parameters as train_model.py
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Validation set size: X_test.shape={X_test.shape}, y_test.shape={y_test.shape}")

    # 4. Load the trained model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SignClassifier(input_size=FEATURE_SIZE, num_classes=NUM_CLASSES)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()

    # 5. Run inference on validation set
    X_test_tensor = torch.FloatTensor(X_test).to(device)
    all_preds = []
    all_labels = y_test.tolist()
    
    with torch.no_grad():
        # Predict in batches to prevent CUDA OOM just in case
        batch_size = 32
        for i in range(0, len(X_test_tensor), batch_size):
            batch_X = X_test_tensor[i:i+batch_size]
            outputs = model(batch_X)
            _, predicted = torch.max(outputs.data, 1)
            all_preds.extend(predicted.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # Calculate overall validation accuracy
    val_acc = (all_preds == all_labels).sum() / len(all_labels) * 100
    print(f"Calculated Validation Accuracy: {val_acc:.2f}%")

    # 6. Filter only the classes that actually have data in the validation set to make the matrix readable
    unique_classes = np.unique(np.concatenate([all_labels, all_preds]))
    filtered_signs = [SIGNS[idx] for idx in unique_classes]
    
    # Compute full confusion matrix, then slice it to only contain active classes
    cm_full = confusion_matrix(all_labels, all_preds, labels=list(range(NUM_CLASSES)))
    cm_filtered = cm_full[unique_classes][:, unique_classes]

    # 7. Plot confusion matrix
    # Dynamic sizing based on how many classes we are plotting
    fig_size = max(8, len(unique_classes) * 0.4)
    plt.figure(figsize=(fig_size, fig_size * 0.8))
    
    # Customize heat map aesthetics to feel premium
    sns.heatmap(
        cm_filtered, 
        annot=True, 
        fmt='d', 
        xticklabels=filtered_signs, 
        yticklabels=filtered_signs, 
        cmap='Blues', 
        cbar=True,
        square=True,
        annot_kws={"size": 9}
    )
    
    plt.ylabel('Actual Label', fontsize=12, fontweight='bold', labelpad=10)
    plt.xlabel('Predicted Label', fontsize=12, fontweight='bold', labelpad=10)
    plt.title(f'Validation Confusion Matrix (Accuracy: {val_acc:.2f}%)\nActive Signs Only', fontsize=14, fontweight='bold', pad=20)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    # Save the plot
    cm_path = os.path.join(os.path.dirname(MODEL_PATH), 'confusion_matrix.png')
    plt.savefig(cm_path, dpi=300)
    plt.close()
    
    print("\n[SUCCESS] Beautiful confusion matrix generated and saved to:")
    print(f"Path: {os.path.abspath(cm_path)}")

if __name__ == "__main__":
    generate_cm()
