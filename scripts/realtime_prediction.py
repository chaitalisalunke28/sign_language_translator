import cv2
import numpy as np
import torch
import sys
import os
import time
import threading
from collections import Counter

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.config import MODEL_PATH, SIGNS, SEQUENCE_LENGTH, NUM_CLASSES, FEATURE_SIZE
from modules.landmark_extractor import LandmarkExtractor
from modules.sequence_builder import SequenceBuilder
from modules.sign_classifier import SignClassifier
from modules.emotion_detector import EmotionDetector
from modules.llm_translator import LLMTranslator
from modules.tts_engine import TTSEngine

def main():
    # Initialize all modules
    print("Initializing modules...")
    extractor = LandmarkExtractor()
    seq_builder = SequenceBuilder(sequence_length=SEQUENCE_LENGTH)
    emotion_detector = EmotionDetector()
    llm = LLMTranslator()
    tts = TTSEngine()
    
    # Initialize and load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SignClassifier(input_size=FEATURE_SIZE, num_classes=NUM_CLASSES)
    
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.to(device)
        model.eval()
        print("Model loaded successfully.")
    else:
        print(f"Warning: Model not found at {MODEL_PATH}. Prediction will return random garbage. Please train the model first.")
        model.to(device)
        model.eval()
        
    cap = cv2.VideoCapture(0)
    
    current_prediction = ""
    sentence = ""
    emotion = "Neutral"
    
    # Sentence construction variables
    sign_buffer = []
    last_added_sign = ""
    last_sign_time = time.time()
    PAUSE_THRESHOLD = 2.0  # seconds
    CONFIDENCE_THRESHOLD = 0.85
    
    # Majority voting variables
    prediction_history = []
    VOTING_WINDOW = 15
    
    print("\n--- Real-Time Sign Language Translator ---")
    print("Press 'q' to quit.")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        features, results = extractor.extract_landmarks(frame)
        
        # Draw landmarks on frame
        frame = extractor.draw_landmarks(frame, results)
        
        # Detect Emotion from current frame instantly
        if results.face_landmarks:
            face_coords = np.array([[res.x, res.y, res.z] for res in results.face_landmarks.landmark]).flatten()
            emotion = emotion_detector.detect_emotion(face_coords)
            
        # Check for sentence end (pause detection)
        current_time = time.time()
        if len(sign_buffer) > 0 and (current_time - last_sign_time) > PAUSE_THRESHOLD:
            gloss_sentence = " ".join(sign_buffer)
            print(f"\n--- Sentence Complete ---")
            print(f"Gloss Sequence: {gloss_sentence} | Emotion: {emotion}")
            
            # Background translation so webcam doesn't freeze
            def translate_and_speak(gloss, emo):
                nonlocal sentence
                translated = llm.translate_gloss(gloss)
                sentence = translated
                print(f"Translated Sentence: {sentence}")
                tts.speak_async(sentence, emo)
                
            threading.Thread(target=translate_and_speak, args=(gloss_sentence, emotion)).start()
            
            # Clear buffer immediately after spawning thread
            sign_buffer.clear()
            last_added_sign = ""
            current_prediction = ""
            
        # Add to sequence and predict
        is_full = seq_builder.add_frame(features)
        
        if is_full:
            # Check if any hands are visible. If not, user is resting.
            hands_detected = results.left_hand_landmarks or results.right_hand_landmarks
            
            if not hands_detected:
                # Don't predict if hands are down, reset the sequence buffer
                seq_builder.clear()
                prediction_history.clear()
            else:
                seq_array = seq_builder.get_sequence()
                seq_tensor = torch.FloatTensor(seq_array).unsqueeze(0).to(device)
                
                with torch.no_grad():
                    output = model(seq_tensor)
                    probabilities = torch.nn.functional.softmax(output, dim=1)
                    predicted_class = torch.argmax(probabilities, dim=1).item()
                    confidence = probabilities[0][predicted_class].item()
                    
                    # Confidence threshold filtering
                    if confidence > CONFIDENCE_THRESHOLD:
                        predicted_sign = SIGNS[predicted_class]
                        prediction_history.append(predicted_sign)
                        
                        # Keep only the last N predictions
                        if len(prediction_history) > VOTING_WINDOW:
                            prediction_history.pop(0)
                            
                        # Only lock in a sign if it dominates the voting window
                        if len(prediction_history) == VOTING_WINDOW:
                            most_common_sign, count = Counter(prediction_history).most_common(1)[0]
                            
                            # E.g. 11 out of 15 frames must agree, preventing single-frame hallucinations
                            if count >= int(VOTING_WINDOW * 0.7) and most_common_sign != last_added_sign:
                                sign_buffer.append(most_common_sign)
                                last_added_sign = most_common_sign
                                last_sign_time = time.time()  # Reset pause timer
                                current_prediction = most_common_sign
                                print(f"Added to buffer: {sign_buffer} (Votes: {count}/{VOTING_WINDOW})")
                                
                                # ALWAYS clear sequence buffer after a confident guess to prevent ghost frames
                                seq_builder.clear() 
                                prediction_history.clear()
                
        # Display overlay on video
        # Show the current growing buffer as the gloss
        display_gloss = " ".join(sign_buffer) if sign_buffer else current_prediction
        cv2.putText(frame, f"Gloss: {display_gloss}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(frame, f"Sentence: {sentence}", (10, 70), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, f"Emotion: {emotion}", (10, 110), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    
        cv2.imshow('Sign Language Translator', frame)
        
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
