import cv2

try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False
    mp = None

class FaceMeshDetector:
    def __init__(self, static_image_mode=False, max_num_faces=3, min_detection_confidence=0.5, min_tracking_confidence=0.5):
        if not MEDIAPIPE_AVAILABLE:
            raise ImportError("MediaPipe is not installed. Please install it (requires Python 3.10 or 3.11).")
            
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=static_image_mode,
            max_num_faces=max_num_faces,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )

    def detect_landmarks(self, image):
        """
        Detects face landmarks in the given image.
        Args:
            image: A BGR image (numpy array).
        Returns:
            results: The processed results containing multi_face_landmarks.
        """
        if not MEDIAPIPE_AVAILABLE:
            return None

        # Convert the BGR image to RGB before processing.
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(image_rgb)
        return results
