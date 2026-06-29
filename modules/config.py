import os

# Base paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(BASE_DIR, "dataset")
MODEL_PATH = os.path.join(BASE_DIR, "models", "sign_classifier.pth")

# Core Constants
SIGNS = [
    # Pronouns
    'I', 'YOU', 'HE', 'SHE', 'WE', 'THEY', 'MY', 'YOUR', 'ME', 'IT', 'THIS', 'THAT',
    # Verbs
    'HAVE', 'NEED', 'WANT', 'GO', 'COME', 'GIVE', 'TAKE', 'EAT', 'DRINK', 'HELP', 'FEEL', 'KNOW', 'UNDERSTAND', 'STOP', 'FINISH', 'SEE', 'LIKE', 'LOVE', 'MAKE', 'DO', 'WORK', 'LIVE', 'PLAY', 'SAY', 'TALK',
    # Nouns
    'PAIN', 'WATER', 'FOOD', 'HOSPITAL', 'DOCTOR', 'MEDICINE', 'BATHROOM', 'HOME', 'STORE', 'SCHOOL', 'STOMACH', 'HEAD', 'BODY', 'FAMILY', 'FRIEND', 'TIME', 'TODAY', 'TOMORROW', 'YESTERDAY', 'NOW', 'LATER', 'MONEY', 'CAR', 'TELEPHONE', 'NAME', 'MORNING', 'NIGHT', 'WEEK', 'YEAR',
    # Prepositions & Articles
    'IN', 'TO', 'THE', 'SOME', 'A', 'AND', 'FOR', 'WITH', 'ON', 'AT',
    # Questions
    'WHAT', 'WHERE', 'WHEN', 'WHY', 'HOW', 'WHO', 'WHICH', 'QUESTION',
    # Adjectives & Adverbs
    'GOOD', 'BAD', 'HAPPY', 'SAD', 'TIRED', 'HOT', 'COLD', 'ANGRY', 'SICK', 'WELL', 'VERY', 'MORE', 'LITTLE', 'MUCH', 'BIG', 'SMALL', 'FAST', 'SLOW', 'UP', 'DOWN',
    # Expressions & Baselines
    'PLEASE', 'THANKYOU', 'SORRY', 'YES', 'NO', 'EXCUSEME', 'WELCOME', 'GOODBYE', 'HELLO', 'OK', 'READY', 'START', 'WAIT', 'DANGER', 'SAFE', 'IDLE'
]
NUM_CLASSES = len(SIGNS)
SEQUENCE_LENGTH = 30
NUM_SEQUENCES = 30
FEATURE_SIZE = 225 # 75 landmarks * 3 coordinates (Pose + Hands)

# Signs worth 15-20 extra capture sequences when retraining (worst live confusions)
PRIORITY_CAPTURE_SIGNS = [
    "IDLE",   # rest hands / between signs — stops random glosses
    "PLEASE", "SORRY",  # model's worst pair
    "BAD", "THANKYOU",
    "EAT", "HOME",
    "I",      # only if still hallucinating after guards
]
