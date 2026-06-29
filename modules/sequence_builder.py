import os
import numpy as np

class SequenceBuilder:
    def __init__(self, sequence_length=30):
        """
        Manages sequences of landmark features.
        :param sequence_length: Number of frames per sign sequence.
        """
        self.sequence_length = sequence_length
        self.sequence_data = []

    def add_frame(self, features):
        """
        Adds a frame's features to the buffer using sliding window.
        Returns: True if buffer has at least one frame (we pad to sequence_length if needed).
        """
        self.sequence_data.append(features)
        if len(self.sequence_data) > self.sequence_length:
            self.sequence_data.pop(0)
        return len(self.sequence_data) >= 1

    def get_sequence(self):
        """
        Returns the current sequence as a NumPy array. If it's not full, pads it.
        """
        if not self.sequence_data:
            return None
            
        if len(self.sequence_data) < self.sequence_length:
            # Pad by repeating the first frame's landmarks to fill up the sequence
            shortage = self.sequence_length - len(self.sequence_data)
            padded = [self.sequence_data[0]] * shortage + self.sequence_data
            return np.array(padded)
            
        return np.array(self.sequence_data)

    def clear(self):
        """Clears the buffer."""
        self.sequence_data = []

    @staticmethod
    def save_sequence(sequence, label, dataset_path, sequence_id):
        """
        Saves a NumPy sequence array into the dataset directory.
        """
        dir_path = os.path.join(dataset_path, label)
        os.makedirs(dir_path, exist_ok=True)
        file_path = os.path.join(dir_path, f"sequence_{sequence_id}.npy")
        np.save(file_path, sequence)
        return file_path
