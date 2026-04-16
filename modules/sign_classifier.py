import torch
import torch.nn as nn

class SignClassifier(nn.Module):
    def __init__(self, input_size=1629, hidden_size=128, num_layers=2, num_classes=10):
        super(SignClassifier, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # BiLSTM module
        self.lstm = nn.LSTM(
            input_size, 
            hidden_size, 
            num_layers, 
            batch_first=True, 
            dropout=0.5,
            bidirectional=True # Key upgrade
        )
        
        # Attention Mechanism: Learnable weights to decide which time steps matter
        # Input size is hidden_size * 2 due to bidirectional
        self.attention = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1)
        )
        
        self.batch_norm = nn.BatchNorm1d(hidden_size * 2)
        
        # Fully connected layers
        self.fc1 = nn.Linear(hidden_size * 2, 64)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        # x shape: (batch_size, sequence_length, input_size)
        
        # Forward propagate LSTM
        lstm_out, _ = self.lstm(x) # lstm_out shape: (batch_size, seq_len, hidden_size * 2)
        
        # --- Apply Attention ---
        # Calculate attention scores for each time step
        attention_weights = self.attention(lstm_out) # (batch_size, seq_len, 1)
        attention_weights = torch.softmax(attention_weights, dim=1)
        
        # Multiply LSTM outputs by their attention weights
        context_vector = lstm_out * attention_weights # (batch_size, seq_len, hidden_size * 2)
        
        # Sum across the sequence length to get the final unified representation
        out = torch.sum(context_vector, dim=1) # (batch_size, hidden_size * 2)
        # -----------------------

        out = self.batch_norm(out)
        
        out = self.fc1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        
        return out
