import streamlit as st
import cv2
import numpy as np
from src.face_mesh import FaceMeshDetector
from src.smile_logic import calculate_happiness_score
from src.utils import save_frame
import time

st.set_page_config(page_title="Smile Assistant", page_icon="😊")

st.title("😊 Smile Assistant")
st.write("Show me your smile! If you smile happily enough, I'll take a picture.")

# Initialize session state for auto-capture
if 'consecutive_smiles' not in st.session_state:
    st.session_state.consecutive_smiles = 0
if 'last_capture_time' not in st.session_state:
    st.session_state.last_capture_time = 0

# Sidebar settings
st.sidebar.header("Settings")
detection_confidence = st.sidebar.slider("Detection Confidence", 0.0, 1.0, 0.5)
tracking_confidence = st.sidebar.slider("Tracking Confidence", 0.0, 1.0, 0.5)
smile_threshold = st.sidebar.slider("Smile Threshold (Score)", 0, 100, 80)

# Initialize detector
try:
    detector = FaceMeshDetector(
        min_detection_confidence=detection_confidence,
        min_tracking_confidence=tracking_confidence
    )
    detector_available = True
except ImportError as e:
    st.error(f"Dependency Error: {e}")
    st.warning("The app will run in 'Webcam Only' mode. Please use Python 3.10/3.11 to enable Face Mesh.")
    detector_available = False

# Placeholder for video feed
frame_placeholder = st.empty()
score_placeholder = st.empty()
message_placeholder = st.empty()

# Webcam input
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    st.error("Could not open webcam.")
else:
    stop_button = st.button("Stop")
    
    while not stop_button:
        ret, frame = cap.read()
        if not ret:
            st.error("Failed to read frame from webcam.")
            break
            
        # Flip frame horizontally for mirror effect
        frame = cv2.flip(frame, 1)
        
        # Detect landmarks
        results = None
        if detector_available:
            results = detector.detect_landmarks(frame)
        
        happiness_score = 0
        
        if results and results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                # Draw landmarks (optional, maybe just for debug or cool effect)
                # mp.solutions.drawing_utils.draw_landmarks(...) 
                # For now, let's just calculate score
                
                # Convert landmarks to list for our logic
                landmarks_list = face_landmarks.landmark
                happiness_score = calculate_happiness_score(landmarks_list)
                
                # Visual feedback on frame
                cv2.putText(frame, f"Score: {int(happiness_score)}", (50, 50), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Update Score UI
        score_placeholder.progress(int(happiness_score))
        score_placeholder.write(f"Happiness Score: {int(happiness_score)}/100")

        # Auto-capture logic
        if happiness_score > smile_threshold:
            st.session_state.consecutive_smiles += 1
        else:
            st.session_state.consecutive_smiles = 0
            
        if st.session_state.consecutive_smiles >= 10:
            # Check if we captured recently to avoid spamming
            current_time = time.time()
            if current_time - st.session_state.last_capture_time > 2.0: # 2 seconds cooldown
                filepath = save_frame(frame)
                st.session_state.last_capture_time = current_time
                message_placeholder.success(f"Captured! Saved to {filepath}")
                # Reset counter slightly to require holding smile
                st.session_state.consecutive_smiles = 0
            else:
                 message_placeholder.info("Smiling great! Cooldown...")
        else:
            message_placeholder.empty()

        # Display frame
        # Convert BGR to RGB for Streamlit
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)
        
        # Streamlit rerun workaround for loop
        # time.sleep(0.01) # Small delay
        
    cap.release()
