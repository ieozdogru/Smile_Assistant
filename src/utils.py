import cv2
import os
import numpy as np
from datetime import datetime

def save_frame(image, folder="captured_smiles"):
    """
    Saves the given image to the specified folder with a timestamp.
    Args:
        image: The BGR image to save.
        folder: The directory to save into.
    Returns:
        filepath: The path to the saved file.
    """
    if not os.path.exists(folder):
        os.makedirs(folder)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = f"smile_{timestamp}.jpg"
    filepath = os.path.join(folder, filename)
    
    cv2.imwrite(filepath, image)
    return filepath

def get_face_bounding_box(landmarks, image_shape):
    """
    Calculates bounding box for a face based on landmarks.
    Args:
        landmarks: List of MediaPipe landmarks (normalized 0-1).
        image_shape: Tuple of (height, width) of the image.
    Returns:
        tuple: (x, y, w, h) bounding box coordinates in pixels.
    """
    if not landmarks or len(landmarks) < 468:
        return None
    
    height, width = image_shape[:2]
    
    # Get all x and y coordinates
    x_coords = [landmark.x for landmark in landmarks]
    y_coords = [landmark.y for landmark in landmarks]
    
    # Find min/max
    x_min = min(x_coords)
    x_max = max(x_coords)
    y_min = min(y_coords)
    y_max = max(y_coords)
    
    # Add padding (20% on each side)
    padding_x = (x_max - x_min) * 0.2
    padding_y = (y_max - y_min) * 0.2
    
    # Convert to pixel coordinates
    x = int((x_min - padding_x) * width)
    y = int((y_min - padding_y) * height)
    w = int((x_max - x_min + 2 * padding_x) * width)
    h = int((y_max - y_min + 2 * padding_y) * height)
    
    # Ensure coordinates are within image bounds
    x = max(0, x)
    y = max(0, y)
    w = min(w, width - x)
    h = min(h, height - y)
    
    return (x, y, w, h)

def crop_face(image, landmarks):
    """
    Crops a face from the image based on landmarks.
    Args:
        image: BGR image (numpy array).
        landmarks: List of MediaPipe landmarks.
    Returns:
        cropped_image: Cropped face image, or None if invalid.
    """
    bbox = get_face_bounding_box(landmarks, image.shape)
    if bbox is None:
        return None
    
    x, y, w, h = bbox
    if w <= 0 or h <= 0:
        return None
    
    cropped = image[y:y+h, x:x+w]
    return cropped

def save_cropped_face(image, landmarks, face_id, folder="captured_smiles"):
    """
    Crops and saves a face from the image.
    Args:
        image: BGR image (numpy array).
        landmarks: List of MediaPipe landmarks.
        face_id: Integer ID for the face (0, 1, 2, etc.).
        folder: Directory to save into.
    Returns:
        filepath: Path to saved file, or None if failed.
    """
    cropped = crop_face(image, landmarks)
    if cropped is None:
        return None
    
    if not os.path.exists(folder):
        os.makedirs(folder)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = f"smile_face{face_id}_{timestamp}.jpg"
    filepath = os.path.join(folder, filename)
    
    cv2.imwrite(filepath, cropped)
    return filepath
