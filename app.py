import cv2
import streamlit as st
import numpy as np
import torch
import os
import time
import threading
from collections import Counter

# Add parent directory to path so we can import 'modules'
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from modules.config import MODEL_PATH, SIGNS, SEQUENCE_LENGTH, NUM_CLASSES, FEATURE_SIZE
from modules.landmark_extractor import LandmarkExtractor
from modules.sequence_builder import SequenceBuilder
from modules.sign_classifier import SignClassifier
from modules.emotion_detector import EmotionDetector
from modules.llm_translator import LLMTranslator
from modules.tts_engine import TTSEngine
from modules.prediction_guards import apply_confusion_disambiguation, apply_core_guards, HIGH_RISK_SIGNS, signs_in_same_group

# Set Page Config
st.set_page_config(
    page_title="Real-Time Holistic Sign Language Translator",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Sleek Glassmorphism CSS Styling
st.markdown("""
<style>
    /* Main Dark Theme background */
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
        color: #f1f5f9;
        font-family: 'Outfit', 'Inter', sans-serif;
    }
    
    /* Headers */
    h1, h2, h3 {
        color: #a5b4fc !important;
        font-weight: 700 !important;
    }
    
    /* Glassmorphism containers */
    .glass-card {
        background: rgba(30, 41, 59, 0.45);
        backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
    }
    
    /* Dynamic Pills for Gloss Queue */
    .gloss-pill {
        background: linear-gradient(90deg, #4f46e5 0%, #3b82f6 100%);
        color: white;
        padding: 8px 16px;
        border-radius: 30px;
        font-size: 1.1rem;
        font-weight: bold;
        display: inline-block;
        margin: 5px;
        box-shadow: 0 4px 15px rgba(59, 130, 246, 0.3);
        border: 1px solid rgba(255, 255, 255, 0.15);
    }
    
    .gloss-arrow {
        color: #a5b4fc;
        font-weight: bold;
        font-size: 1.2rem;
        margin: 0 8px;
    }

    /* Translation Text Output Card */
    .translation-box {
        background: rgba(16, 185, 129, 0.1);
        border-left: 5px solid #10b981;
        border-radius: 8px;
        padding: 16px;
        font-size: 1.4rem;
        font-weight: 500;
        color: #34d399;
        margin: 15px 0;
    }

    /* Telemetry Labels */
    .telemetry-label {
        font-weight: 600;
        color: #94a3b8;
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------
# STATE INITIALIZATION
# ----------------------------------------------------
if 'conversation_buffer' not in st.session_state:
    st.session_state.conversation_buffer = []
if 'translated_sentence' not in st.session_state:
    st.session_state.translated_sentence = "Awaiting gestured conversation..."
if 'detected_emotion' not in st.session_state:
    st.session_state.detected_emotion = "Neutral"
if 'active_prediction' not in st.session_state:
    st.session_state.active_prediction = "None"
if 'tts_trigger' not in st.session_state:
    st.session_state.tts_trigger = False
if 'emotion_probs' not in st.session_state:
    st.session_state.emotion_probs = {"Neutral": 1.0, "Happy": 0.0, "Serious": 0.0, "Question": 0.0}

# ----------------------------------------------------
# HAND SHAPE VERIFICATION HELPER
# ----------------------------------------------------
def get_extended_finger_count(hand_landmarks):
    """
    Calculates the number of extended fingers on a hand using MediaPipe landmarks.
    Returns: int (number of extended fingers, 0 to 4).
    """
    if not hand_landmarks:
        return 0
        
    extended_fingers = 0
    # MediaPipe hand landmarks indices:
    # Wrist: 0
    # Fingers list of tuples (tip_idx, mcp_idx)
    # Index: (8, 5), Middle: (12, 9), Ring: (16, 13), Pinky: (20, 17)
    fingers = [(8, 5), (12, 9), (16, 13), (20, 17)]
    
    # Extract coordinates
    coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark])
    wrist = coords[0]
    
    def dist(p1, p2):
        return np.linalg.norm(p1 - p2)
        
    for tip, mcp in fingers:
        d_tip = dist(coords[tip], wrist)
        d_mcp = dist(coords[mcp], wrist)
        # If the tip is significantly further from the wrist than the knuckle, it's extended
        if d_tip > d_mcp * 1.15:
            extended_fingers += 1
            
    return extended_fingers

def validate_hand_landmarks(hand_landmarks, prev_hand_landmarks=None):
    """
    Validates if the hand landmarks are stable, anatomically correct, and not distorted/collapsed.
    Returns: (is_valid, jitter_score, collapse_reason)
    """
    if not hand_landmarks:
        return True, 0.0, ""
        
    coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark])
    wrist = coords[0]
    
    def dist(p1, p2):
        return np.linalg.norm(p1 - p2)
        
    # Check for palm size collapse (only flags extreme track loss)
    palm_size = dist(coords[9], wrist)
    if palm_size < 0.012:
        return False, 0.0, "Palm size too small (collapsed structure)"
        
    return True, 0.0, ""

# ----------------------------------------------------
# PIPELINE SERVICE CACHING
# ----------------------------------------------------
@st.cache_resource
def load_translator_services():
    extractor = LandmarkExtractor()
    seq_builder = SequenceBuilder(sequence_length=SEQUENCE_LENGTH)
    emotion_detector = EmotionDetector()
    llm = LLMTranslator()
    tts = TTSEngine()
    
    # Initialize and load sign model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SignClassifier(input_size=FEATURE_SIZE, num_classes=NUM_CLASSES)
    
    if os.path.exists(MODEL_PATH):
        try:
            model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
            model.to(device)
            model.eval()
            print("[App] Sequence model loaded successfully.")
        except Exception as e:
            print(f"[App] Error loading sequence model: {e}")
    else:
        print(f"[App] Warning: Sign classifier model not found. Prediction will output baseline.")
        model.to(device)
        model.eval()
        
    return extractor, seq_builder, emotion_detector, llm, tts, model, device

extractor, seq_builder, emotion_detector, llm, tts, model, device = load_translator_services()

# ----------------------------------------------------
# SIDEBAR CONTROL PANEL
# ----------------------------------------------------
st.sidebar.markdown("## ⚙️ Translation Settings")

# API & Heuristics Controls
st.sidebar.markdown("### 🔑 API & Safety Controls")
groq_key_input = st.sidebar.text_input("Groq API Key (Optional)", type="password", help="Paste your Groq API key here to unlock Llama3 translation completions.")
enable_heuristics = st.sidebar.toggle("🔒 Advanced Motion Guards", value=True, help="Extra trajectory/zone checks. Core anti-hallucination guards are always on.")

if groq_key_input:
    llm.set_api_key(groq_key_input)

# Audio Controls
st.sidebar.markdown("### 🔊 Text-To-Speech Adjusters")
tts_rate = st.sidebar.slider("Speech Rate / Pacing", min_value=100, max_value=250, value=150, step=10)
tts_volume = st.sidebar.slider("Speaker Volume", min_value=0.0, max_value=1.0, value=0.9, step=0.1)

# Pipeline Constants
st.sidebar.markdown("### 🎯 Decision Thresholds")
confidence_thresh = st.sidebar.slider("Classifier Confidence Threshold", min_value=0.50, max_value=0.98, value=0.85, step=0.01)
margin_thresh = st.sidebar.slider("Min Top-1 vs Top-2 Margin (confused pairs)", min_value=0.05, max_value=0.30, value=0.12, step=0.01)
voting_window_size = st.sidebar.slider("Majority Voting Window Size", min_value=3, max_value=25, value=7, step=2)
pause_threshold = st.sidebar.slider("Conversational Commit Pause (s)", min_value=1.0, max_value=8.0, value=2.5, step=0.5)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📂 Custom Dataset Statistics")
st.sidebar.markdown(f"**Target Signs:** {len(SIGNS)} classes")
st.sidebar.markdown(f"**Temporal Depth:** {SEQUENCE_LENGTH} frames per sequence")
st.sidebar.markdown(f"**Feature Size:** {FEATURE_SIZE} landmark properties")

# ----------------------------------------------------
# MAIN DASHBOARD INTERFACE
# ----------------------------------------------------
st.markdown("# 🤟 Real-Time Holistic Sign Language Translator")
st.markdown("##### Bridging sign expressions and conversational speech using Multi-Modal BiLSTM Sequence Networks & LLM Refinement.")

col_camera, col_analytics = st.columns([1.2, 1.0])

with col_camera:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("### 📹 High-FPS Sensory Camera Feed")
    
    # Camera toggle button
    run_feed = st.checkbox("🔌 Activate Translation Camera Feed", value=False, help="Toggle to power up your webcam and start translating.")
    
    # Large Camera Placeholder
    image_placeholder = st.empty()
    if not run_feed:
        # Beautiful standby screen
        standby = np.zeros((480, 640, 3), dtype=np.uint8) + 15
        cv2.putText(standby, "Webcam Standby Mode", (130, 220), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (70, 70, 70), 2, cv2.LINE_AA)
        cv2.putText(standby, "Check the box above to start...", (150, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (50, 50, 50), 2, cv2.LINE_AA)
        image_placeholder.image(standby, channels="BGR")
        
    st.markdown('</div>', unsafe_allow_html=True)

with col_analytics:
    # ----------------------------------------------------
    # DYNAMIC EMOTION TELEMETRY (trained SVM/Logistic Regression charts)
    # ----------------------------------------------------
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("### 📊 Sensory Emotion Telemetry")
    
    # Display the current locked-in emotion
    current_emo = st.session_state.detected_emotion
    color_map = {"Neutral": "#64748b", "Happy": "#10b981", "Serious": "#ef4444", "Question": "#3b82f6"}
    border_color = color_map.get(current_emo, "#64748b")
    
    st.markdown(f"""
        <div style="background: rgba(255,255,255,0.03); border-radius: 8px; padding: 12px; border-left: 5px solid {border_color}; margin-bottom:15px;">
            <span class="telemetry-label">Active Emotional Tone</span>
            <div style="font-size: 1.8rem; font-weight: bold; color: {border_color};">{current_emo}</div>
        </div>
    """, unsafe_allow_html=True)
    
    # Visual Probability Bar chart
    st.write("**Expression Profile Breakdown:**")
    for emo, prob in st.session_state.emotion_probs.items():
        st.write(f"{emo}: {int(prob * 100)}%")
        st.progress(float(prob))
        
    st.markdown('</div>', unsafe_allow_html=True)

    # ----------------------------------------------------
    # CONVERSATIONAL STATE & GLOSS CARD
    # ----------------------------------------------------
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("### 🗣️ Conversational Synthesis")
    
    st.write("**Accumulated Gloss Queue:**")
    buffer_container = st.empty()
    
    # Render current buffer
    def render_buffer(buf):
        if not buf:
            return "<div style='color: #475569; font-style: italic; padding: 10px;'>Queue is empty. Begin signing...</div>"
        html = "<div style='padding: 10px;'>"
        for i, word in enumerate(buf):
            html += f"<span class='gloss-pill'>{word}</span>"
            if i < len(buf) - 1:
                html += "<span class='gloss-arrow'>➔</span>"
        html += "</div>"
        return html
        
    buffer_container.markdown(render_buffer(st.session_state.conversation_buffer), unsafe_allow_html=True)
    
    st.write("**LLM Refined Sentence:**")
    translation_container = st.empty()
    translation_container.markdown(f'<div class="translation-box">"{st.session_state.translated_sentence}"</div>', unsafe_allow_html=True)
    
    # Interaction Buttons
    col_btn1, col_btn2 = st.columns([1, 1])
    with col_btn1:
        commit_btn = st.button("🚀 Translate Conversation", use_container_width=True, help="Force the LLM to interpret the current gloss queue.")
    with col_btn2:
        clear_btn = st.button("🧹 Reset Buffer", use_container_width=True, help="Clear the accumulated gloss queue.")
        
    if clear_btn:
        st.session_state.conversation_buffer.clear()
        st.session_state.translated_sentence = "Awaiting gestured conversation..."
        st.session_state.active_prediction = "None"
        buffer_container.markdown(render_buffer(st.session_state.conversation_buffer), unsafe_allow_html=True)
        translation_container.markdown(f'<div class="translation-box">"{st.session_state.translated_sentence}"</div>', unsafe_allow_html=True)
        st.toast("Accumulation buffer cleared successfully.")
        
    st.markdown('</div>', unsafe_allow_html=True)

# ----------------------------------------------------
# STREAM PROCESSING LOOP (CAMERA)
# ----------------------------------------------------
if run_feed:
    # Robust Windows Camera initialization: try DirectShow first (extremely fast), with fallback indexes
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(1)
        
    if not cap.isOpened():
        st.error("Fatal Error: Could not access any webcam (Index 0 or 1). Please ensure your camera is connected and not in use by another app.")
        run_feed = False
    else:
        # Enable low-latency camera buffer mode (prevents video frame lag)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    
    # From config import DATASET_PATH
    from modules.config import DATASET_PATH
    
    # Find signs that actually have data folders in the dataset path to prevent hallucinating unrecorded signs
    active_signs_indices = [i for i, sign in enumerate(SIGNS) if os.path.isdir(os.path.join(DATASET_PATH, sign))]
    if not active_signs_indices:
        active_signs_indices = list(range(len(SIGNS)))
        
    cooldown_counter = 0
    no_hands_counter = 0
    idle_reset_counter = 0
    rest_frames_counter = 0
    
    # Reset active services at camera start
    seq_builder.clear()
    st.session_state.commit_flash_frames = 0
    st.session_state.commit_flash_sign = ""
    
    # State tracking variables
    prediction_history = []
    last_added_sign = ""
    last_sign_time = time.time()
    
    # Instant wrist trackers for velocity flight calculations
    last_lh_wrist = None
    last_rh_wrist = None
    
    # Raw wrist histories for absolute movement verification (immune to head/body motion)
    raw_lh_wrist_history = []
    raw_rh_wrist_history = []
    
    # State tracking variables for landmark stability and wrist speed history
    prev_lh_landmarks = None
    prev_rh_landmarks = None
    wrist_speed_history = []
    lh_wrist_history = []
    rh_wrist_history = []
    
    while run_feed:
        # Flush older frames from camera buffer to prevent build-up lag
        for _ in range(2):
            cap.grab()
        ret, frame = cap.read()
        if not ret:
            st.error("Fatal: Webcam feed disconnected.")
            break
            
        frame = cv2.flip(frame, 1) # Normal mirrored reflection
        features, results = extractor.extract_landmarks(frame)
        frame = extractor.draw_landmarks(frame, results)
        
        # Get raw wrist coordinates for motion tracking (unnormalized absolute camera space)
        lh_raw_wrist = None
        rh_raw_wrist = None
        
        if results.left_hand_landmarks:
            lh_raw_wrist = np.array([results.left_hand_landmarks.landmark[0].x, 
                                     results.left_hand_landmarks.landmark[0].y, 
                                     results.left_hand_landmarks.landmark[0].z])
        elif results.pose_landmarks:
            lh_raw_wrist = np.array([results.pose_landmarks.landmark[15].x, 
                                     results.pose_landmarks.landmark[15].y, 
                                     results.pose_landmarks.landmark[15].z])
                                    
        if results.right_hand_landmarks:
            rh_raw_wrist = np.array([results.right_hand_landmarks.landmark[0].x, 
                                     results.right_hand_landmarks.landmark[0].y, 
                                     results.right_hand_landmarks.landmark[0].z])
        elif results.pose_landmarks:
            rh_raw_wrist = np.array([results.pose_landmarks.landmark[16].x, 
                                     results.pose_landmarks.landmark[16].y, 
                                     results.pose_landmarks.landmark[16].z])
                                    
        # Append to sliding history buffers
        if lh_raw_wrist is not None:
            raw_lh_wrist_history.append(lh_raw_wrist)
        else:
            raw_lh_wrist_history.append(np.zeros(3))
            
        if rh_raw_wrist is not None:
            raw_rh_wrist_history.append(rh_raw_wrist)
        else:
            raw_rh_wrist_history.append(np.zeros(3))
            
        if len(raw_lh_wrist_history) > SEQUENCE_LENGTH:
            raw_lh_wrist_history.pop(0)
        if len(raw_rh_wrist_history) > SEQUENCE_LENGTH:
            raw_rh_wrist_history.pop(0)
            
        # Calculate instantaneous wrist movement speed for transitional flight detection
        lh_speed = 0.0
        rh_speed = 0.0
        if results.pose_landmarks:
            lm_lh = results.pose_landmarks.landmark[15]
            lm_rh = results.pose_landmarks.landmark[16]
            current_lh = np.array([lm_lh.x, lm_lh.y, lm_lh.z])
            current_rh = np.array([lm_rh.x, lm_rh.y, lm_rh.z])
            
            # Track wrist history coordinates for position variance check (dual-guard stability)
            lh_wrist_history.append(current_lh[:2])
            rh_wrist_history.append(current_rh[:2])
            
            if last_lh_wrist is not None:
                lh_speed = np.linalg.norm(current_lh - last_lh_wrist)
            if last_rh_wrist is not None:
                rh_speed = np.linalg.norm(current_rh - last_rh_wrist)
                
            last_lh_wrist = current_lh
            last_rh_wrist = current_rh
        else:
            last_lh_wrist = None
            last_rh_wrist = None
            
        if len(lh_wrist_history) > 15:
            lh_wrist_history.pop(0)
        if len(rh_wrist_history) > 15:
            rh_wrist_history.pop(0)
            
        active_wrist_speed = max(lh_speed, rh_speed)
        
        # Track speed history to check for motion stability (suppressing transitions)
        wrist_speed_history.append(active_wrist_speed)
        if len(wrist_speed_history) > 15:
            wrist_speed_history.pop(0)
            
        is_stable = True
        recent_max_speed = 0.0
        if len(wrist_speed_history) >= 10:
            recent_max_speed = max(wrist_speed_history)
            if recent_max_speed > 0.035:
                is_stable = False
                
        # Dual-guard: check position standard deviation over the sliding history
        lh_wrist_std = 0.0
        rh_wrist_std = 0.0
        if len(lh_wrist_history) >= 10:
            lh_wrist_std = np.max(np.std(lh_wrist_history, axis=0))
        if len(rh_wrist_history) >= 10:
            rh_wrist_std = np.max(np.std(rh_wrist_history, axis=0))
            
        active_lh = results.left_hand_landmarks is not None
        active_rh = results.right_hand_landmarks is not None
        
        if active_lh and lh_wrist_std > 0.040:
            is_stable = False
        if active_rh and rh_wrist_std > 0.040:
            is_stable = False
        
        # 1. Real-Time Emotion Classification
        if results.face_landmarks:
            face_coords = np.array([[res.x, res.y, res.z] for res in results.face_landmarks.landmark]).flatten()
            
            # Check if ML SVM model is loaded
            if emotion_detector.pipeline is not None:
                try:
                    # Spatial Normalization
                    face_points = face_coords.reshape(468, 3)
                    nose = face_points[0]
                    face_points = face_points - nose
                    top_head = face_points[10]
                    chin = face_points[152]
                    face_height = np.linalg.norm(top_head - chin)
                    
                    if face_height > 0.001:
                        face_points = face_points / face_height
                        
                    normalized_flat = face_points.flatten().reshape(1, -1)
                    
                    # 1. Class probabilities
                    if hasattr(emotion_detector.pipeline, "predict_proba"):
                        proba = emotion_detector.pipeline.predict_proba(normalized_flat)[0]
                        emotions_keys = ["Neutral", "Happy", "Serious", "Question"]
                        st.session_state.emotion_probs = {emotions_keys[i]: float(proba[i]) for i in range(4)}
                        
                    # 2. Predicted label
                    st.session_state.detected_emotion = emotion_detector.detect_emotion(face_coords)
                except Exception as e:
                    # Fallback on telemetry probabilities
                    st.session_state.detected_emotion = emotion_detector.detect_emotion(face_coords)
            else:
                # Heuristic mapping fallback
                st.session_state.detected_emotion = emotion_detector.detect_emotion(face_coords)
                # Static mapping fallback for telemetry chart
                st.session_state.emotion_probs = {"Neutral": 0.0, "Happy": 0.0, "Serious": 0.0, "Question": 0.0}
                st.session_state.emotion_probs[st.session_state.detected_emotion] = 1.0
                
        # If user signed and paused, commit sentence!
        current_time = time.time()
        force_commit = commit_btn
        # Trigger instantly if hands have been in rest position or absent for >= 10 frames (~0.3s)
        pause_commit = len(st.session_state.conversation_buffer) > 0 and (
            (current_time - last_sign_time) > pause_threshold or rest_frames_counter >= 10
        )
        
        # Or if explicitly signed FINISH
        explicit_commit = len(st.session_state.conversation_buffer) > 0 and st.session_state.conversation_buffer[-1] == "FINISH"
        
        if force_commit or pause_commit or explicit_commit:
            # Prepare gloss sequence string
            gloss_sentence = " ".join(st.session_state.conversation_buffer)
            
            # Suppress trailing 'FINISH' in spoken sentences
            if gloss_sentence.endswith(" FINISH"):
                gloss_sentence = gloss_sentence[:-7]
            elif gloss_sentence == "FINISH":
                gloss_sentence = ""
                
            if gloss_sentence:
                # 1. Run LLM translation synchronously in the main thread (thread-safe for session_state)
                translated = llm.translate_gloss(gloss_sentence)
                st.session_state.translated_sentence = translated
                
                # 2. Synthesize vocal output asynchronously inside a secondary thread (safe from COM and streamlit errors)
                def voice_only(text, emotion_label, speed, vol):
                    try:
                        # On Windows, COM must be initialized per thread
                        import pythoncom
                        pythoncom.CoInitialize()
                    except ImportError:
                        pass
                    try:
                        import pyttsx3
                        voice_engine = pyttsx3.init()
                        
                        # Match standard speed and volume
                        voice_engine.setProperty('rate', speed)
                        voice_engine.setProperty('volume', vol)
                        
                        # Emotion adjustments
                        if emotion_label == "Happy":
                            voice_engine.setProperty('rate', int(speed * 1.15))
                            voice_engine.setProperty('volume', min(vol * 1.1, 1.0))
                        elif emotion_label == "Serious":
                            voice_engine.setProperty('rate', int(speed * 0.85))
                            voice_engine.setProperty('volume', max(vol * 0.8, 0.2))
                            
                        voices = voice_engine.getProperty('voices')
                        voice_engine.setProperty('voice', voices[1].id if len(voices) > 1 else voices[0].id)
                        
                        print(f"[TTS Async] Speaking ('{emotion_label}'): {text}")
                        voice_engine.say(text)
                        voice_engine.runAndWait()
                        voice_engine.stop()
                    except Exception as e:
                        print(f"[TTS Async Error] Failed to synthesize speech: {e}")
                    finally:
                        try:
                            import pythoncom
                            pythoncom.CoUninitialize()
                        except Exception:
                            pass
                            
                threading.Thread(
                    target=voice_only, 
                    args=(translated, st.session_state.detected_emotion, tts_rate, tts_volume)
                ).start()
                
            # Clear buffers
            st.session_state.conversation_buffer.clear()
            prediction_history.clear()
            seq_builder.clear()
            last_added_sign = ""
            st.session_state.active_prediction = "None"
            last_sign_time = time.time()
            cooldown_counter = 3 # Reduced transition cooldown to 3 frames (~0.1s)
            idle_reset_counter = 0 # Reset idle counter
            rest_frames_counter = 0 # Reset rest counter
            commit_btn = False # Reset flag
            
        # Determine current frame-level prediction
        current_frame_prediction = "IDLE"
        
        # Ensure hands are visible in the frame to trigger prediction
        hands_detected = results.left_hand_landmarks is not None or results.right_hand_landmarks is not None
        
        # 3. Predict gesture sign sequence (Only add frames when hands are actually detected!)
        if hands_detected:
            is_full = seq_builder.add_frame(features)
        else:
            is_full = False
        
        # Calculate landmark distortion state
        is_distorted = False
        lh_reason = ""
        rh_reason = ""
        if hands_detected:
            lh_valid, lh_jitter, lh_reason = validate_hand_landmarks(results.left_hand_landmarks, prev_lh_landmarks)
            rh_valid, rh_jitter, rh_reason = validate_hand_landmarks(results.right_hand_landmarks, prev_rh_landmarks)
            if not lh_valid or not rh_valid:
                is_distorted = True
                
        # Calculate rest position state
        is_resting = False
        if results.pose_landmarks:
            pl = results.pose_landmarks.landmark
            mid_shoulder_y = (pl[11].y + pl[12].y) / 2
            mid_hip_y = (pl[23].y + pl[24].y) / 2
            torso_height = max(0.1, abs(mid_hip_y - mid_shoulder_y))
            
            # Identify active hand wrist y
            has_lh = results.left_hand_landmarks is not None
            has_rh = results.right_hand_landmarks is not None
            
            if has_rh:
                active_wrist_y = results.right_hand_landmarks.landmark[0].y
            elif has_lh:
                active_wrist_y = results.left_hand_landmarks.landmark[0].y
            else:
                active_wrist_y = pl[16].y if (results.right_hand_landmarks is not None) else pl[15].y
                
            if active_wrist_y > mid_shoulder_y + 1.15 * torso_height:
                is_resting = True
                
        # Track hand rest frames for instant translation commit
        if (not hands_detected) or is_resting:
            rest_frames_counter += 1
        else:
            rest_frames_counter = 0
            last_sign_time = time.time()  # Active gesture reset: prevent mid-gesture pause cuts
                
        if not hands_detected:
            no_hands_counter += 1
            current_frame_prediction = "IDLE"
            if no_hands_counter > 15:
                seq_builder.clear()
                prediction_history.clear()
        else:
            no_hands_counter = 0
            
            # Apply suppressions
            if enable_heuristics and is_distorted:
                current_frame_prediction = "IDLE"
                reason = lh_reason if not lh_valid else rh_reason
                print(f"[Suppression] Distorted landmarks - {reason}")
            elif enable_heuristics and is_resting:
                current_frame_prediction = "IDLE"
                print(f"[Suppression] Low hand rest position near hips")
            else:
                # Proceed to prediction
                if is_full:
                    if cooldown_counter > 0:
                        cooldown_counter -= 1
                        current_frame_prediction = "IDLE"
                    else:
                        seq_array = seq_builder.get_sequence()
                        seq_tensor = torch.FloatTensor(seq_array).unsqueeze(0).to(device)
                        
                        with torch.no_grad():
                            output = model(seq_tensor)
                            
                            # Logit-level masking to shield against dilution from 74 untrained classes
                            masked_output = output.clone()
                            inactive_indices = [i for i in range(len(SIGNS)) if i not in active_signs_indices]
                            if inactive_indices:
                                masked_output[0, inactive_indices] = -1e9
                                
                            probabilities = torch.nn.functional.softmax(masked_output, dim=1)
                            predicted_class = torch.argmax(probabilities, dim=1).item()
                            confidence = probabilities[0][predicted_class].item()
                            
                            # Dynamic confidence threshold: raise it if hand is in rapid motion flight
                            dynamic_confidence_thresh = confidence_thresh
                            if active_wrist_speed > 0.06:
                                dynamic_confidence_thresh = min(0.95, confidence_thresh + 0.1)
                                
                            predicted_sign_candidate = SIGNS[predicted_class]
                            is_guarded_sign = predicted_sign_candidate in HIGH_RISK_SIGNS
                            
                            # Let guarded signs pass with a lower confidence threshold since the specialized guards will filter/correct them
                            min_allowed_confidence = 0.50 if is_guarded_sign else dynamic_confidence_thresh
                            
                            if predicted_class in active_signs_indices and confidence > min_allowed_confidence:
                                predicted_sign = predicted_sign_candidate
                                
                                # Get hand detection states and extended fingers for disambiguation
                                has_lh = results.left_hand_landmarks is not None
                                has_rh = results.right_hand_landmarks is not None
                                lh_fingers = get_extended_finger_count(results.left_hand_landmarks) if has_lh else -1
                                rh_fingers = get_extended_finger_count(results.right_hand_landmarks) if has_rh else -1
                                active_fingers = max(lh_fingers, rh_fingers)

                                # --- ALWAYS-ON DISAMBIGUATION + CORE GUARDS ---
                                predicted_sign, predicted_class, dis_reason = apply_confusion_disambiguation(
                                    predicted_sign, predicted_class, probabilities, SIGNS,
                                    active_fingers, st.session_state.detected_emotion, results=results, margin_thresh=margin_thresh
                                )
                                if dis_reason:
                                    print(f"[Disambiguation] {dis_reason}")

                                predicted_sign, core_ok, core_reason = apply_core_guards(
                                    predicted_sign, confidence, probabilities, SIGNS, results,
                                    active_fingers, is_resting, is_stable, margin_thresh
                                )
                                if not core_ok:
                                    print(f"[CoreGuard] {core_reason}")
                                    current_frame_prediction = "IDLE"
                                    prediction_history.append(current_frame_prediction)
                                    if len(prediction_history) > voting_window_size:
                                        prediction_history.pop(0)
                                    continue

                                # Verify if the sign matches physical motion & shape requirements
                                is_verified = True
                                
                                # 1. Calculate raw wrist standard deviation over the sliding history
                                lh_raw_active = [f for f in raw_lh_wrist_history if not np.all(f == 0)]
                                rh_raw_active = [f for f in raw_rh_wrist_history if not np.all(f == 0)]
                                
                                lh_raw_std = np.std(lh_raw_active, axis=0) if len(lh_raw_active) >= 10 else np.zeros(3)
                                rh_raw_std = np.std(rh_raw_active, axis=0) if len(rh_raw_active) >= 10 else np.zeros(3)
                                
                                lh_wrist_raw_std = np.max(lh_raw_std) if len(lh_raw_active) >= 10 else 0.0
                                rh_wrist_raw_std = np.max(rh_raw_std) if len(rh_raw_active) >= 10 else 0.0
                                active_wrist_raw_std = max(lh_wrist_raw_std, rh_wrist_raw_std)
                                
                                # Rule 1: Hand presence check for all signs except IDLE
                                if enable_heuristics and predicted_sign != "IDLE" and not (has_lh or has_rh):
                                    is_verified = False
                                    print(f"[Verification] Rejected '{predicted_sign}' - no hands detected in camera frame")
                                    
                                # Rule 2: Motion suppression for dynamic signs using raw movement tracking
                                STATIC_SIGNS = {'IDLE', 'YES', 'NO', 'OK', 'READY', 'WAIT', 'SAFE', 'DANGER'}
                                if enable_heuristics and is_verified and predicted_sign not in STATIC_SIGNS:
                                    required_std = 0.004  # General dynamic signs (relaxed from 0.008)
                                    if predicted_sign in {"HOSPITAL", "FEEL", "PLEASE", "SORRY", "HAPPY", "THANKYOU"}:
                                        required_std = 0.006  # Highly active chest signs (relaxed from 0.012)
                                        
                                    if active_wrist_raw_std < required_std:
                                        is_verified = False
                                        print(f"[Verification] Rejected '{predicted_sign}' - hand is stationary/resting (raw std: {active_wrist_raw_std:.5f} < {required_std:.4f})")
                                        
                                # Rule 3: Sign Spatial & Shape Validator (SSSV)
                                if enable_heuristics and is_verified and results.pose_landmarks:
                                    pl = results.pose_landmarks.landmark
                                    
                                    # Body Reference Metrics from Pose
                                    left_shoulder = pl[11]
                                    right_shoulder = pl[12]
                                    left_hip = pl[23]
                                    right_hip = pl[24]
                                    
                                    # Midpoints & Scales
                                    mid_shoulder_y = (left_shoulder.y + right_shoulder.y) / 2
                                    mid_hip_y = (left_hip.y + right_hip.y) / 2
                                    torso_height = max(0.1, abs(mid_hip_y - mid_shoulder_y))
                                    shoulder_width = max(0.1, abs(left_shoulder.x - right_shoulder.x))
                                    midline_x = (left_shoulder.x + right_shoulder.x) / 2
                                    neck_y = mid_shoulder_y - 0.12 * torso_height
                                    
                                    # Identify active hand wrist coordinates (absolute range: 0 to 1)
                                    active_wrist_y = 0.5
                                    active_wrist_x = 0.5
                                    if has_rh:
                                        active_wrist_y = results.right_hand_landmarks.landmark[0].y
                                        active_wrist_x = results.right_hand_landmarks.landmark[0].x
                                    elif has_lh:
                                        active_wrist_y = results.left_hand_landmarks.landmark[0].y
                                        active_wrist_x = results.left_hand_landmarks.landmark[0].x
                                    else:
                                        active_wrist_y = pl[16].y if (rh_wrist_raw_std >= lh_wrist_raw_std) else pl[15].y
                                        active_wrist_x = pl[16].x if (rh_wrist_raw_std >= lh_wrist_raw_std) else pl[15].x
                                        
                                    # REST POSITION SUPPRESSION (highly relaxed)
                                    if active_wrist_y > mid_shoulder_y + 1.15 * torso_height:
                                        is_verified = False
                                        print(f"[SSSV] Rejected '{predicted_sign}' - Hand is in low rest position near hips")
                                        
                                    # A. Chest Zone Signs: PLEASE, SORRY, FEEL, HAPPY, I, MY (extended area)
                                    elif predicted_sign in {"PLEASE", "SORRY", "FEEL", "HAPPY", "I", "MY"}:
                                        in_chest_y = (neck_y - 0.2 * torso_height <= active_wrist_y <= mid_shoulder_y + 0.85 * torso_height)
                                        in_chest_x = (midline_x - 0.9 * shoulder_width <= active_wrist_x <= midline_x + 0.9 * shoulder_width)
                                        if not (in_chest_y and in_chest_x):
                                            is_verified = False
                                            print(f"[SSSV] Rejected '{predicted_sign}' - Hand not in chest zone")
                                            
                                    # B. Stomach Zone Signs: STOMACH
                                    elif predicted_sign == "STOMACH":
                                        in_stomach_y = (mid_shoulder_y + 0.2 * torso_height <= active_wrist_y <= mid_hip_y + 0.3 * torso_height)
                                        in_stomach_x = (midline_x - 0.8 * shoulder_width <= active_wrist_x <= midline_x + 0.8 * shoulder_width)
                                        if not (in_stomach_y and in_stomach_x):
                                            is_verified = False
                                            print(f"[SSSV] Rejected 'STOMACH' - Hand not in stomach zone")
                                            
                                    # C. Face/Head Zone Signs: EAT, DRINK, HELLO, KNOW, HOME (extended upper torso/head zone)
                                    elif predicted_sign in {"EAT", "DRINK", "HELLO", "KNOW", "HOME"}:
                                        in_head_y = (active_wrist_y <= mid_shoulder_y + 0.5 * torso_height)
                                        if not in_head_y:
                                            is_verified = False
                                            print(f"[SSSV] Rejected '{predicted_sign}' - Hand not in head/face zone")
                                            
                                    # D. Face-to-Chest Transition Zone Signs: THANKYOU
                                    elif predicted_sign == "THANKYOU":
                                        in_thankyou_y = (active_wrist_y <= mid_shoulder_y + 0.85 * torso_height)
                                        if not in_thankyou_y:
                                            is_verified = False
                                            print(f"[SSSV] Rejected 'THANKYOU' - Hand not in face-to-chest zone")
                                            
                                    # E. Opposite Shoulder/Arm Crossing: HOSPITAL
                                    elif predicted_sign == "HOSPITAL":
                                        is_crossed = False
                                        if has_rh:
                                            is_crossed = (active_wrist_x > midline_x + 0.02 * shoulder_width)
                                        elif has_lh:
                                            is_crossed = (active_wrist_x < midline_x - 0.02 * shoulder_width)
                                        else:
                                            if rh_wrist_raw_std >= lh_wrist_raw_std:
                                                is_crossed = (pl[16].x > midline_x + 0.02 * shoulder_width)
                                            else:
                                                is_crossed = (pl[15].x < midline_x - 0.02 * shoulder_width)
                                                
                                        in_hospital_y = (neck_y - 0.2 * torso_height <= active_wrist_y <= mid_shoulder_y + 0.8 * torso_height)
                                        
                                        if not (is_crossed and in_hospital_y):
                                            is_verified = False
                                            print(f"[SSSV] Rejected 'HOSPITAL' - Hand not crossed past midline or in range")
                                            
                                # Rule 4: Hand shape verifications
                                if enable_heuristics and is_verified:
                                    if predicted_sign == "SORRY" and active_fingers > 1:
                                        is_verified = False
                                        print(f"[Verification] Rejected 'SORRY' - Hand is not a closed fist (fingers: {active_fingers})")
                                    elif predicted_sign == "I" and (active_fingers < 1 or active_fingers > 2):
                                        is_verified = False
                                        print(f"[Verification] Rejected 'I' - Hand is not a pointing index (fingers: {active_fingers})")
                                    elif predicted_sign in {"MY", "HAPPY", "PLEASE", "THANKYOU"} and active_fingers < 3:
                                        is_verified = False
                                        print(f"[Verification] Rejected '{predicted_sign}' - Hand is not fully open (fingers: {active_fingers})")
                                    elif predicted_sign == "FEEL" and active_fingers < 2:
                                        is_verified = False
                                        print(f"[Verification] Rejected 'FEEL' - Hand is not open/pointing (fingers: {active_fingers})")
                                    elif predicted_sign in {"YES", "NO"} and active_fingers >= 4:
                                        is_verified = False
                                        print(f"[Verification] Rejected '{predicted_sign}' - Hand is open (fingers: {active_fingers})")
                                    elif predicted_sign == "HOSPITAL" and (active_fingers < 1 or active_fingers >= 4):
                                        is_verified = False
                                        print(f"[Verification] Rejected 'HOSPITAL' - Hand shape incorrect (fingers: {active_fingers})")
                                        
                                # Rule 5: Motion Trajectory Verification with Body-relative Scale Normalization
                                if enable_heuristics and is_verified:
                                    # Bypass trajectory checks entirely if the neural network is highly confident (>= 0.85)
                                    if confidence >= 0.85:
                                        print(f"[Verification] Bypassing trajectory checks for high-confidence '{predicted_sign}' ({confidence:.2f})")
                                    else:
                                        active_history = rh_raw_active if has_rh else (lh_raw_active if has_lh else [])
                                        
                                        # Enforce history building for dynamic trajectory signs
                                        if predicted_sign in {"FEEL", "HAPPY", "PLEASE", "SORRY", "THANKYOU"}:
                                            if len(active_history) < 10:
                                                is_verified = False
                                                print(f"[Verification] Rejected '{predicted_sign}' - Insufficient history for trajectory check (history size: {len(active_history)})")
                                                
                                        if is_verified and len(active_history) >= 10:
                                            xs = [p[0] for p in active_history]
                                            ys = [p[1] for p in active_history]
                                            std_x = np.std(xs)
                                            std_y = np.std(ys)
                                            
                                            # Normalization scales from body size
                                            scale_x = shoulder_width if (results.pose_landmarks) else 0.25
                                            scale_y = torso_height if (results.pose_landmarks) else 0.35
                                            
                                            norm_std_x = std_x / scale_x
                                            norm_std_y = std_y / scale_y
                                            
                                            net_y_up = ys[0] - ys[-1]
                                            norm_net_y_up = net_y_up / scale_y
                                            
                                            net_y_down = ys[-1] - ys[0]
                                            norm_net_y_down = net_y_down / scale_y
                                            
                                            # A. FEEL (Linear Vertical Upward Motion)
                                            if predicted_sign == "FEEL":
                                                if norm_std_y < 0.003 or norm_net_y_up < 0.001:
                                                    is_verified = False
                                                    print(f"[Verification] Rejected 'FEEL' - Trajectory not upward (norm_std_y: {norm_std_y:.4f}, norm_net_y_up: {norm_net_y_up:.4f})")
                                                    
                                            # B. HAPPY (Linear Vertical Upward Motion, slightly relaxed)
                                            elif predicted_sign == "HAPPY":
                                                if norm_std_y < 0.003 or norm_net_y_up < 0.001:
                                                    is_verified = False
                                                    print(f"[Verification] Rejected 'HAPPY' - Trajectory not upward brushing (norm_std_y: {norm_std_y:.4f}, norm_net_y_up: {norm_net_y_up:.4f})")
                                                    
                                            # C. PLEASE & SORRY (Circular Chest Movement, relaxed circular bounds)
                                            elif predicted_sign in {"PLEASE", "SORRY"}:
                                                if norm_std_x < 0.002 or norm_std_y < 0.002:
                                                    is_verified = False
                                                    print(f"[Verification] Rejected '{predicted_sign}' - Trajectory not circular (norm_std_x: {norm_std_x:.4f}, norm_std_y: {norm_std_y:.4f})")
                                                    
                                            # D. THANKYOU (Linear Vertical Downward Motion)
                                            elif predicted_sign == "THANKYOU":
                                                if norm_std_y < 0.003 or norm_net_y_down < 0.001:
                                                    is_verified = False
                                                    print(f"[Verification] Rejected 'THANKYOU' - Trajectory not downward (norm_std_y: {norm_std_y:.4f}, norm_net_y_down: {norm_net_y_down:.4f})")
                                                
                                if is_verified:
                                    current_frame_prediction = predicted_sign
                                else:
                                    current_frame_prediction = "IDLE"
                            else:
                                current_frame_prediction = "IDLE"
                                
        # Update prediction history
        prediction_history.append(current_frame_prediction)
        if len(prediction_history) > voting_window_size:
            prediction_history.pop(0)
            
        # --- LIVE DISPLAY SMOOTHING (Decoupled Visual Feedback) ---
        if prediction_history:
            most_common_disp, disp_count = Counter(prediction_history).most_common(1)[0]
            # Require at least 65% of the window to display the prediction
            required_disp_count = max(3, int(len(prediction_history) * 0.65))
            if most_common_disp != "IDLE" and disp_count >= required_disp_count:
                st.session_state.active_prediction = most_common_disp
            else:
                st.session_state.active_prediction = "None"
        else:
            st.session_state.active_prediction = "None"
            
        # --- MAJORITY VOTING FOR ACCUMULATED QUEUE COMMIT ---
        if len(prediction_history) == voting_window_size:
            most_common_sign, count = Counter(prediction_history).most_common(1)[0]
            
            # Lower ratio (0.65) for high-risk signs to match display threshold exactly, 0.72 for other signs
            commit_ratio = 0.65 if most_common_sign in {"I", "FEEL", "HAPPY", "SORRY", "PLEASE", "BAD", "THANKYOU", "EAT", "HOME", "KNOW", "STOMACH", "WANT"} else 0.72
            STATIC_SIGNS = {'IDLE', 'YES', 'NO', 'OK', 'READY', 'WAIT', 'SAFE', 'DANGER'}
            is_dynamic_sign = most_common_sign not in STATIC_SIGNS
            
            # Auto-reset last_added_sign with 15 frames (~0.5s) sustained idle/rest lock
            if most_common_sign == "IDLE" or not hands_detected or st.session_state.active_prediction in {"None", "IDLE"}:
                idle_reset_counter += 1
                if idle_reset_counter >= 15:
                    last_added_sign = ""
            else:
                idle_reset_counter = 0
            
            if count >= int(voting_window_size * commit_ratio) and (is_stable or is_dynamic_sign):
                if most_common_sign != "IDLE":
                    # Check if the sign is same as last added, OR belongs to the same confusion group as last added,
                    # OR has already been registered in this single sentence to prevent duplicates!
                    is_confused_duplicate = (most_common_sign == last_added_sign) or (
                        last_added_sign != "" and signs_in_same_group(most_common_sign, last_added_sign)
                    ) or (most_common_sign in st.session_state.conversation_buffer)
                    
                    if not is_confused_duplicate:
                        st.session_state.conversation_buffer.append(most_common_sign)
                        last_added_sign = most_common_sign
                        last_sign_time = time.time() # Reset pause timer
                        st.toast(f"Added Gloss: '{most_common_sign}'")
                        
                        # Trigger visual registration alert flash on camera feed
                        st.session_state.commit_flash_frames = 12
                        st.session_state.commit_flash_sign = most_common_sign
                        
                        cooldown_counter = 2 # Reduced transition cooldown to 2 frames (~0.06s)
                        idle_reset_counter = 0 # Reset idle counter
                        prediction_history.clear()
                    
        # Update Web Display
        # Draw dynamic UI borders and info directly onto the frame
        h, w, _ = frame.shape
        cv2.rectangle(frame, (0, h - 80), (w, h), (0, 0, 0), -1)
        
        # Display current predictive stats on bottom overlay
        cv2.putText(frame, f"Predicting Sign: {st.session_state.active_prediction}", (20, h - 45), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        
        # Compute status strings for telemetry line
        stability_str = "Stable" if is_stable else "Moving"
        tracking_str = "Stable"
        if not hands_detected:
            tracking_str = "No Hands"
        elif is_distorted:
            tracking_str = "Distorted"
            
        status_line = f"Voice: {st.session_state.detected_emotion}  |  Motion: {stability_str}  |  Tracking: {tracking_str}"
        cv2.putText(frame, status_line, (20, h - 15), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (165, 180, 252), 2, cv2.LINE_AA)
        
        # Draw status border (green if active prediction, otherwise default blue)
        border_color = (79, 70, 229) # Indigo
        border_thickness = 8
        if st.session_state.active_prediction != "None":
            border_color = (16, 185, 129) # Green
            
        # Draw status border and registered header if alert flash is active
        if st.session_state.get("commit_flash_frames", 0) > 0:
            st.session_state.commit_flash_frames -= 1
            border_color = (153, 211, 52) # Neon Mint Green (BGR: 153, 211, 52)
            border_thickness = 18
            
            # Draw semi-transparent header black background
            cv2.rectangle(frame, (0, 0), (w, 65), (0, 0, 0), -1)
            
            # Render centered bold text alert
            alert_text = f"// REGISTERED: {st.session_state.commit_flash_sign} //"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.9
            text_thickness = 3
            text_size = cv2.getTextSize(alert_text, font, font_scale, text_thickness)[0]
            text_x = (w - text_size[0]) // 2
            text_y = 32 + (text_size[1] // 2)
            cv2.putText(frame, alert_text, (text_x, text_y), font, font_scale, (153, 211, 52), text_thickness, cv2.LINE_AA)
            
        cv2.rectangle(frame, (0, 0), (w, h), border_color, border_thickness)
        
        image_placeholder.image(frame, channels="BGR")
        buffer_container.markdown(render_buffer(st.session_state.conversation_buffer), unsafe_allow_html=True)
        translation_container.markdown(f'<div class="translation-box">"{st.session_state.translated_sentence}"</div>', unsafe_allow_html=True)
        
        # Store landmarks for next frame jitter calculation
        prev_lh_landmarks = results.left_hand_landmarks
        prev_rh_landmarks = results.right_hand_landmarks
        
    cap.release()
