import cv2
import os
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
