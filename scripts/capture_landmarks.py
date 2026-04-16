import cv2
import os
import sys

# Add parent directory to the path so we can import 'modules'
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.landmark_extractor import LandmarkExtractor
from modules.sequence_builder import SequenceBuilder

# Define configuration
DATASET_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dataset")
SIGNS = ['PLEASE', 'SORRY', 'MORE', 'WATER', 'FINISH']
NUM_SEQUENCES = 50 # Capture slightly more idle frames to establish a strong resting baseline
SEQUENCE_LENGTH = 30

def capture_data():
    cap = cv2.VideoCapture(0)
    extractor = LandmarkExtractor()
    seq_builder = SequenceBuilder(sequence_length=SEQUENCE_LENGTH)

    for action in SIGNS:
        print(f"\n--- Collecting data for {action} ---")
        print("Press 's' to start collecting, or 'q' to quit completely.")

        # Wait for user to get ready
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            cv2.putText(frame, f'Sign: {action} | Press S to start', (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.imshow('Capture Sequences', frame)
            
            key = cv2.waitKey(10) & 0xFF
            if key == ord('s'):
                break
            if key == ord('q'):
                cap.release()
                cv2.destroyAllWindows()
                return

        for sequence in range(NUM_SEQUENCES):
            seq_builder.clear()
            frame_num = 0

            # Loop through frames
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                features, results = extractor.extract_landmarks(frame)
                
                if frame_num == 0:
                    cv2.putText(frame, f'Get ready for Seq {sequence} for {action}', (10, 50), 
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
                    cv2.imshow('Capture Sequences', extractor.draw_landmarks(frame, results))
                    cv2.waitKey(2000) # Give them 2 seconds before the next sequence
                
                # Add features to the builder buffer
                is_full = seq_builder.add_frame(features)
                
                # Feedback text
                cv2.putText(frame, f'Collecting Seq {sequence} for {action}...', (10, 50), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
                cv2.imshow('Capture Sequences', extractor.draw_landmarks(frame, results))
                
                cv2.waitKey(10)
                
                if is_full:
                    # Sequence collected, save it!
                    np_seq = seq_builder.get_sequence()
                    if np_seq is not None:
                        SequenceBuilder.save_sequence(np_seq, action, DATASET_PATH, sequence)
                    break
                    
                frame_num += 1

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    capture_data()
