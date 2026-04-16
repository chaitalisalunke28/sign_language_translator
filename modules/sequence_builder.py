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
        Returns: True if buffer matches sequence_length.
        """
        self.sequence_data.append(features)
        if len(self.sequence_data) > self.sequence_length:
            self.sequence_data.pop(0)
        return len(self.sequence_data) == self.sequence_length

    def get_sequence(self):
        """
        Returns the current sequence as a NumPy array if it's full.
        """
        if len(self.sequence_data) == self.sequence_length:
            return np.array(self.sequence_data)
        return None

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
