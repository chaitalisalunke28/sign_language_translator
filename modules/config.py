import os

# Base paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(BASE_DIR, "dataset")
MODEL_PATH = os.path.join(BASE_DIR, "models", "sign_classifier.pth")

# Core Constants
SIGNS = ['HELLO', 'THANKYOU', 'YES', 'NO', 'HELP', 'STOP', 'GO', 'EAT', 'DRINK', 'STORE', 'PLEASE', 'SORRY', 'MORE', 'WATER', 'FINISH', 'IDLE']
NUM_CLASSES = len(SIGNS)
SEQUENCE_LENGTH = 30
NUM_SEQUENCES = 30
FEATURE_SIZE = 225 # 75 landmarks * 3 coordinates (Pose + Hands)
