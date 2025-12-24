import math

def calculate_distance(p1, p2):
    """Calculates Euclidean distance between two points."""
    return math.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)

def calculate_happiness_score(landmarks):
    """
    Improved happiness score calculation using multiple factors for better accuracy.
    Includes anger and sadness detection to reduce false positives.
    Args:
        landmarks: A list of normalized landmarks from MediaPipe.
    Returns:
        dict: {
            'score': float (0-100),
            'anger_penalty': float (0-30),
            'sadness_penalty': float (0-20),
            'emotion': str ('happy', 'angry', 'sad', 'neutral')
        }
    """
    if not landmarks or len(landmarks) < 468:
        return {'score': 0.0, 'anger_penalty': 0.0, 'sadness_penalty': 0.0, 'emotion': 'neutral'}

    # Key landmarks
    # Mouth: 61 (left corner), 291 (right corner), 13 (upper lip), 14 (lower lip)
    # Eyes: 33 (left outer), 263 (right outer)
    # Nose: 4 (tip) - for reference point
    # Eyebrows: 70 (left inner), 107 (right inner), 63 (left outer), 296 (right outer)
    
    left_corner = landmarks[61]
    right_corner = landmarks[291]
    upper_lip = landmarks[13]
    lower_lip = landmarks[14]
    left_eye = landmarks[33]
    right_eye = landmarks[263]
    nose_tip = landmarks[4]
    
    # Eyebrow landmarks for anger detection
    left_eyebrow_inner = landmarks[70]
    right_eyebrow_inner = landmarks[107]
    left_eyebrow_outer = landmarks[63]
    right_eyebrow_outer = landmarks[296]
    
    # Calculate distances
    mouth_width = calculate_distance(left_corner, right_corner)
    mouth_height = calculate_distance(upper_lip, lower_lip)
    eye_distance = calculate_distance(left_eye, right_eye)
    
    if eye_distance == 0:
        return {'score': 0.0, 'anger_penalty': 0.0, 'sadness_penalty': 0.0, 'emotion': 'neutral'}
    
    # Factor 1: Mouth width ratio (normalized by eye distance)
    # Neutral: ~0.40-0.45, Smile: ~0.50-0.60
    width_ratio = mouth_width / eye_distance
    
    # Factor 2: Mouth corner elevation
    # In a smile, corners move upward relative to lip center
    lip_center_y = (upper_lip.y + lower_lip.y) / 2
    corner_avg_y = (left_corner.y + right_corner.y) / 2
    # Positive value means corners are above lip center (good for smile)
    elevation = lip_center_y - corner_avg_y
    
    # Factor 3: Mouth opening check
    # Smile usually has slight opening, too much = surprise/shock (not smile)
    opening_ratio = mouth_height / mouth_width if mouth_width > 0 else 0
    
    # Calculate individual scores
    # Score 1: Width (0-50 points)
    if width_ratio < 0.40:
        width_score = 0.0
    elif width_ratio < 0.50:
        width_score = ((width_ratio - 0.40) / 0.10) * 30  # 0-30
    elif width_ratio < 0.60:
        width_score = 30 + ((width_ratio - 0.50) / 0.10) * 20  # 30-50
    else:
        width_score = 50.0
    
    # Score 2: Corner elevation (0-40 points)
    # Normalize by face size
    elevation_normalized = elevation / eye_distance
    if elevation_normalized < 0.0:  # Corners below lip center (frown)
        elevation_score = 0.0
    elif elevation_normalized < 0.05:
        elevation_score = (elevation_normalized / 0.05) * 20  # 0-20
    elif elevation_normalized < 0.10:
        elevation_score = 20 + ((elevation_normalized - 0.05) / 0.05) * 20  # 20-40
    else:
        elevation_score = 40.0
    
    # Score 3: Opening penalty (subtract points if mouth too open)
    opening_penalty = 0.0
    if opening_ratio > 0.35:  # Mouth too open
        opening_penalty = min(30, (opening_ratio - 0.35) * 100)
    
    # Factor 4: Anger Detection - Eyebrow position
    # Angry faces have lowered eyebrows (eyebrows closer to eyes)
    left_eye_top = landmarks[159]  # Top of left eye
    right_eye_top = landmarks[386]  # Top of right eye
    
    # Calculate eyebrow to eye distance
    left_eyebrow_eye_dist = abs(left_eyebrow_inner.y - left_eye_top.y)
    right_eyebrow_eye_dist = abs(right_eyebrow_inner.y - right_eye_top.y)
    avg_eyebrow_eye_dist = (left_eyebrow_eye_dist + right_eyebrow_eye_dist) / 2
    
    # Normalize by face size
    eyebrow_eye_ratio = avg_eyebrow_eye_dist / eye_distance
    
    # Anger penalty: Lower eyebrows (smaller ratio) = more anger
    anger_penalty = 0.0
    if eyebrow_eye_ratio < 0.08:  # Very close eyebrows (angry)
        anger_penalty = 30.0
    elif eyebrow_eye_ratio < 0.12:  # Close eyebrows (slightly angry)
        anger_penalty = 15.0 + ((0.12 - eyebrow_eye_ratio) / 0.04) * 15.0  # 15-30
    elif eyebrow_eye_ratio < 0.15:  # Slightly lowered
        anger_penalty = ((0.15 - eyebrow_eye_ratio) / 0.03) * 15.0  # 0-15
    
    # Factor 5: Sadness Detection - Mouth corners down
    # Sad faces have corners below lip center
    lip_center_y = (upper_lip.y + lower_lip.y) / 2
    corner_avg_y = (left_corner.y + right_corner.y) / 2
    
    # If corners are below lip center, it's sadness
    sadness_penalty = 0.0
    if corner_avg_y > lip_center_y:  # Corners below center (sad)
        corner_drop = (corner_avg_y - lip_center_y) / eye_distance
        if corner_drop > 0.05:  # Significant drop
            sadness_penalty = 20.0
        elif corner_drop > 0.03:  # Moderate drop
            sadness_penalty = 10.0 + ((corner_drop - 0.03) / 0.02) * 10.0  # 10-20
        elif corner_drop > 0.01:  # Slight drop
            sadness_penalty = (corner_drop / 0.01) * 10.0  # 0-10
    
    # Combine scores
    final_score = width_score + elevation_score - opening_penalty - anger_penalty - sadness_penalty
    
    # Ensure score is between 0 and 100
    final_score = max(0.0, min(100.0, final_score))
    
    # Determine emotion
    if anger_penalty > 20:
        emotion = 'angry'
    elif sadness_penalty > 15:
        emotion = 'sad'
    elif final_score > 60:
        emotion = 'happy'
    else:
        emotion = 'neutral'
    
    return {
        'score': final_score,
        'anger_penalty': anger_penalty,
        'sadness_penalty': sadness_penalty,
        'emotion': emotion
    }
