import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    PLOT_AVAILABLE = True
except ImportError:
    PLOT_AVAILABLE = False

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.sign_classifier import SignClassifier
from modules.config import DATASET_PATH, MODEL_PATH, NUM_CLASSES, FEATURE_SIZE

def train_model():
    X_path = os.path.join(DATASET_PATH, 'X.npy')
    y_path = os.path.join(DATASET_PATH, 'y.npy')
    
    if not os.path.exists(X_path) or not os.path.exists(y_path):
        print("Dataset not found. Please run create_dataset.py first.")
        return
        
    X = np.load(X_path)
    y = np.load(y_path)
    
    print(f"Loaded dataset - X: {X.shape}, y: {y.shape}")
    
    if len(X) == 0:
        print("Dataset is empty. Add data using capture_landmarks.py")
        return
        
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Advanced Data Augmentation Function
    def augment_dataset(X_data, y_data, noise_level=0.01, num_copies=4):
        X_aug = [X_data]
        y_aug = [y_data]
        
        for _ in range(num_copies):
            X_new = X_data.copy()
            
            # 1. Spatial Noise (Simulates slight hand trembling/tracking offsets)
            noise = np.random.normal(0, noise_level, X_new.shape)
            X_new = X_new + noise
            
            # 2. Temporal Shift (Simulates the user starting the sign slightly early or late)
            for i in range(len(X_new)):
                shift = np.random.randint(-3, 4) # Shift up to 3 frames
                if shift != 0:
                    # Roll the frames. This roughly approximates a delayed start.
                    X_new[i] = np.roll(X_new[i], shift, axis=0)
                    
            # 3. Random Frame Masking (Simulates MediaPipe tracking glitches)
            # Randomly zero out 1-2 frames completely
            for i in range(len(X_new)):
                num_dropped_frames = np.random.randint(1, 3) 
                drop_indices = np.random.choice(range(len(X_new[i])), num_dropped_frames, replace=False)
                X_new[i, drop_indices, :] = 0.0
                    
            X_aug.append(X_new)
            y_aug.append(y_data)
            
        return np.vstack(X_aug), np.hstack(y_aug)
        
    print(f"Original Training data: {X_train.shape}")
    X_train_aug, y_train_aug = augment_dataset(X_train, y_train, noise_level=0.03, num_copies=4)
    print(f"Augmented Training data: {X_train_aug.shape}")

    # Convert arrays to PyTorch tensors
    X_train_tensor = torch.FloatTensor(X_train_aug)
    y_train_tensor = torch.LongTensor(y_train_aug)
    X_test_tensor = torch.FloatTensor(X_test)
    y_test_tensor = torch.LongTensor(y_test)
    
    # Create dataloaders
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
    
    # Initialize the model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SignClassifier(input_size=FEATURE_SIZE, num_classes=NUM_CLASSES)
    model.to(device)
    
    # Compute PyTorch Class Weights to dynamically fix Dataset Imbalances
    # If a class has 50 videos and another has 10, the loss function mathematically
    # forces the AI to pay 5x more attention to the smaller class.
    class_sample_counts = np.bincount(y_train, minlength=NUM_CLASSES)
    class_sample_counts_safe = np.where(class_sample_counts == 0, 1, class_sample_counts) # Prevent div by 0
    weights = 1.0 / class_sample_counts_safe
    weights = weights * len(y_train) / NUM_CLASSES
    weights[class_sample_counts == 0] = 0.0 # Zero out empty classes
    class_weights_tensor = torch.FloatTensor(weights).to(device)
    
    # Loss and optimizer with L2 Regularization (weight_decay) and Imbalance Penalties
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4) # Added weight decay
    
    num_epochs = 300 # Reduced from 500 since we have 4x the data per epoch now
    print(f"Starting training on {device} for {num_epochs} epochs...")
    
    best_val_acc = 0.0
    patience = 25
    epochs_no_improve = 0
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=10)
    
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            
            # Forward pass
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            
            # Backward and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += batch_y.size(0)
            correct += (predicted == batch_y).sum().item()
            
        train_acc = 100 * correct / total
        
        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                outputs = model(batch_X)
                _, predicted = torch.max(outputs.data, 1)
                val_total += batch_y.size(0)
                val_correct += (predicted == batch_y).sum().item()
                
        val_acc = 100 * (val_correct / val_total) if val_total > 0 else 0
        
        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {total_loss/len(train_loader):.4f}, '
                  f'Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%')
                  
        scheduler.step(val_acc)
                  
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            epochs_no_improve = 0
            os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
            torch.save(model.state_dict(), MODEL_PATH)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping triggered at epoch {epoch+1}!")
                break
            
    # Always save the final model if we never had a "best" (e.g., if there's no val data)
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"Training completed. Model saved to {MODEL_PATH}")

    # --- Generate Confusion Matrix ---
    from modules.config import SIGNS
    model.load_state_dict(torch.load(MODEL_PATH))
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch_X, batch_y in test_loader:
            batch_X = batch_X.to(device)
            outputs = model(batch_X)
            _, predicted = torch.max(outputs.data, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(batch_y.numpy())
            
    if PLOT_AVAILABLE:
        cm = confusion_matrix(all_labels, all_preds)
        plt.figure(figsize=(10,8))
        sns.heatmap(cm, annot=True, fmt='d', xticklabels=SIGNS, yticklabels=SIGNS, cmap='Blues')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.title('Validation Confusion Matrix')
        cm_path = os.path.join(os.path.dirname(MODEL_PATH), 'confusion_matrix.png')
        plt.savefig(cm_path)
        print(f"Confusion matrix saved to {cm_path}")
    else:
        print("Install matplotlib and seaborn to output visual confusion matrices.")

if __name__ == "__main__":
    train_model()
