import streamlit as st
import cv2
import numpy as np
from src.face_mesh import FaceMeshDetector
from src.smile_logic import calculate_happiness_score
from src.utils import save_frame, save_cropped_face, get_face_bounding_box
import time
import hashlib

st.set_page_config(page_title="Smile Assistant", page_icon="😊")

st.title("😊 Smile Assistant")
st.write("Show me your smile! If you smile happily enough, I'll take a picture.")

# Initialize session state for auto-capture (multi-face support)
if 'face_counters' not in st.session_state:
    st.session_state.face_counters = {}  # {face_id: consecutive_smiles_count}
if 'last_capture_time' not in st.session_state:
    st.session_state.last_capture_time = 0
if 'face_ids' not in st.session_state:
    st.session_state.face_ids = {}  # {face_index: stable_face_id}

# Sidebar settings
st.sidebar.header("Settings")
detection_confidence = st.sidebar.slider("Detection Confidence", 0.0, 1.0, 0.5)
tracking_confidence = st.sidebar.slider("Tracking Confidence", 0.0, 1.0, 0.5)
smile_threshold = st.sidebar.slider("Smile Threshold (Score)", 0, 100, 80)

# Initialize detector (max 3 faces)
try:
    detector = FaceMeshDetector(
        max_num_faces=3,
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
        
        # Detect landmarks (multi-face)
        results = None
        if detector_available:
            results = detector.detect_landmarks(frame)
        
        # Process each detected face
        face_data = []  # List of {face_id, score, emotion, landmarks, bbox}
        
        if results and results.multi_face_landmarks:
            frame_height, frame_width = frame.shape[:2]
            
            for face_idx, face_landmarks in enumerate(results.multi_face_landmarks):
                landmarks_list = face_landmarks.landmark
                
                # Calculate happiness score with emotion detection
                score_result = calculate_happiness_score(landmarks_list)
                score = score_result['score']
                emotion = score_result['emotion']
                anger_penalty = score_result['anger_penalty']
                sadness_penalty = score_result['sadness_penalty']
                
                # Generate stable face ID based on landmark positions
                # Use center of face as identifier
                face_center_x = sum(lm.x for lm in landmarks_list[:10]) / 10
                face_center_y = sum(lm.y for lm in landmarks_list[:10]) / 10
                face_hash = hashlib.md5(f"{face_center_x:.3f}_{face_center_y:.3f}".encode()).hexdigest()[:8]
                
                # Map face index to stable ID
                if face_idx not in st.session_state.face_ids:
                    st.session_state.face_ids[face_idx] = face_hash
                face_id = st.session_state.face_ids.get(face_idx, face_hash)
                
                # Get bounding box for visualization
                bbox = get_face_bounding_box(landmarks_list, frame.shape)
                
                face_data.append({
                    'face_id': face_id,
                    'face_idx': face_idx,
                    'score': score,
                    'emotion': emotion,
                    'anger_penalty': anger_penalty,
                    'sadness_penalty': sadness_penalty,
                    'landmarks': landmarks_list,
                    'bbox': bbox
                })
                
                # Draw bounding box and score on frame
                if bbox:
                    x, y, w, h = bbox
                    # Color based on score and emotion
                    if score > smile_threshold and emotion == 'happy':
                        color = (0, 255, 0)  # Green for happy smile
                    elif emotion == 'angry':
                        color = (0, 0, 255)  # Red for angry
                    elif emotion == 'sad':
                        color = (255, 0, 255)  # Magenta for sad
                    else:
                        color = (255, 255, 0)  # Cyan for neutral/low score
                    
                    # Draw rectangle
                    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                    
                    # Draw score and emotion
                    label = f"Face #{face_idx+1}: {int(score)} ({emotion})"
                    if anger_penalty > 0:
                        label += f" [Angry:-{int(anger_penalty)}]"
                    if sadness_penalty > 0:
                        label += f" [Sad:-{int(sadness_penalty)}]"
                    
                    cv2.putText(frame, label, (x, y - 10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Update Score UI (show all faces)
        if face_data:
            score_text = "**Detected Faces:**\n\n"
            for face in face_data:
                emoji = "😊" if face['emotion'] == 'happy' else "😠" if face['emotion'] == 'angry' else "😢" if face['emotion'] == 'sad' else "😐"
                score_text += f"{emoji} Face #{face['face_idx']+1}: **{int(face['score'])}/100** ({face['emotion']})"
                if face['anger_penalty'] > 0:
                    score_text += f" [Angry: -{int(face['anger_penalty'])}]"
                if face['sadness_penalty'] > 0:
                    score_text += f" [Sad: -{int(face['sadness_penalty'])}]"
                score_text += "\n"
            score_placeholder.markdown(score_text)
        else:
            score_placeholder.write("No faces detected")

        # Auto-capture logic (multi-face)
        current_time = time.time()
        faces_to_capture = []  # List of faces that should be captured
        
        # Process each face's counter
        for face in face_data:
            face_id = face['face_id']
            score = face['score']
            emotion = face['emotion']
            
            # Initialize counter for this face if not exists
            if face_id not in st.session_state.face_counters:
                st.session_state.face_counters[face_id] = 0
            
            # Only count if score is above threshold AND emotion is happy
            if score > smile_threshold and emotion == 'happy':
                st.session_state.face_counters[face_id] += 1
                
                # Check if this face should be captured (10 consecutive frames)
                if st.session_state.face_counters[face_id] >= 10:
                    faces_to_capture.append(face)
            else:
                # Reset counter if score drops or emotion is not happy
                st.session_state.face_counters[face_id] = 0
        
        # Capture faces that meet the criteria
        if faces_to_capture:
            # Check cooldown
            if current_time - st.session_state.last_capture_time > 2.0:  # 2 seconds cooldown
                captured_files = []
                
                for face in faces_to_capture:
                    # Crop and save each smiling face
                    filepath = save_cropped_face(
                        frame, 
                        face['landmarks'], 
                        face['face_idx'],
                        folder="captured_smiles"
                    )
                    
                    if filepath:
                        captured_files.append(f"Face #{face['face_idx']+1}: {filepath}")
                        # Reset counter for this face
                        st.session_state.face_counters[face['face_id']] = 0
                
                if captured_files:
                    st.session_state.last_capture_time = current_time
                    message_text = "**Captured!**\n\n"
                    for file_info in captured_files:
                        message_text += f"✅ {file_info}\n"
                    message_placeholder.success(message_text)
            else:
                message_placeholder.info(f"Smiling great! Cooldown... ({len(faces_to_capture)} face(s) ready)")
        else:
            # Show status if any faces are close to capture
            close_faces = [f for f in face_data 
                          if f['score'] > smile_threshold and 
                          f['emotion'] == 'happy' and 
                          st.session_state.face_counters.get(f['face_id'], 0) > 0]
            
            if close_faces:
                status_text = "**Getting ready to capture...**\n\n"
                for face in close_faces:
                    count = st.session_state.face_counters.get(face['face_id'], 0)
                    status_text += f"Face #{face['face_idx']+1}: {count}/10 frames\n"
                message_placeholder.info(status_text)
            else:
                message_placeholder.empty()

        # Display frame
        # Convert BGR to RGB for Streamlit
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)
        
        # Streamlit rerun workaround for loop
        # time.sleep(0.01) # Small delay
        
    cap.release()
