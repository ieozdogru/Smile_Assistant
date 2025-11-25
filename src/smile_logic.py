import math

def calculate_distance(p1, p2):
    """Calculates Euclidean distance between two points."""
    return math.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)

def calculate_happiness_score(landmarks):
    """
    Calculates a happiness score based on face landmarks.
    Args:
        landmarks: A list of normalized landmarks from MediaPipe.
    Returns:
        score: A float between 0 and 100.
    """
    if not landmarks:
        return 0.0

    # Key landmarks for smile detection
    # Left Corner: 61, Right Corner: 291
    # Upper Lip Top: 13, Lower Lip Bottom: 14
    # We can also use 0 and 17 for center of lips if needed, but 13/14 is good for vertical opening.
    # Actually, for a smile, the mouth widens.
    
    left_corner = landmarks[61]
    right_corner = landmarks[291]
    upper_lip = landmarks[13]
    lower_lip = landmarks[14]

    # Calculate mouth width
    mouth_width = calculate_distance(left_corner, right_corner)

    # Calculate mouth opening (height)
    mouth_height = calculate_distance(upper_lip, lower_lip)

    # Calculate a ratio. 
    # A neutral face has a certain width. A smile increases width.
    # However, without calibration, it's hard to be exact.
    # Let's use a heuristic: 
    # We can compare mouth width to some other stable metric, like distance between eyes, 
    # or just tune the raw width if the face is at a relatively constant distance.
    # Better yet, let's look at the angle or the ratio of width to jaw width.
    # For simplicity as requested: "Calculate the Euclidean distance and angles"
    
    # Let's try a simple heuristic first: Mouth Width / Inter-ocular distance (to be scale invariant)
    # Left Eye Outer: 33, Right Eye Outer: 263
    left_eye = landmarks[33]
    right_eye = landmarks[263]
    face_width = calculate_distance(left_eye, right_eye)
    
    if face_width == 0:
        return 0

    ratio = mouth_width / face_width

    # Typical neutral ratio is around 0.35 - 0.45
    # Smiling ratio is > 0.5
    
    # Normalize to 0-100
    # Let's say 0.4 is 0 score, 0.6 is 100 score.
    min_ratio = 0.40
    max_ratio = 0.55
    
    score = (ratio - min_ratio) / (max_ratio - min_ratio) * 100
    score = max(0, min(100, score))
    
    return score
