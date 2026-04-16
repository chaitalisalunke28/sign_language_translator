## Real-Time Holistic Sign Language Translator

This project implements a **real-time multimodal sign language translation pipeline** with:

- **Holistic landmarks** from MediaPipe (hands + face + pose)
- **Sequence deep learning model** for sign / gloss recognition
- **LLM-based gloss-to-text refinement**
- **Emotion detection** from facial landmarks
- **Emotion-aware Text-to-Speech (TTS)** output

### Project Structure

- `dataset/` – saved landmark sequences (`.npy`) organized by sign label
- `models/` – trained model checkpoints and label encoders
- `modules/`
  - `landmark_extractor.py` – MediaPipe holistic wrapper
  - `sequence_builder.py` – sliding-window sequence utilities
  - `sign_classifier.py` – sequence model + training helpers
  - `llm_translator.py` – gloss-to-text using LLM / fallback
  - `emotion_detector.py` – emotion classifier from facial landmarks
  - `tts_engine.py` – emotion-aware speech synthesis
- `scripts/`
  - `capture_landmarks.py` – record labeled sign samples via webcam
  - `create_dataset.py` – consolidate raw recordings into dataset splits
  - `train_model.py` – train the sequence classifier
  - `realtime_prediction.py` – full realtime demo (camera → speech)

### Quick Start

1. **Install dependencies**

```bash
pip install -r requirements.txt
```

2. **Record data**

```bash
python -m scripts.capture_landmarks --label HELLO
```

3. **Train model**

```bash
python -m scripts.train_model
```

4. **Run realtime demo**

```bash
python -m scripts.realtime_prediction
```

See inline docstrings in each module for details on configuration and extension.

