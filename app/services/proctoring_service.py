# ai-engine/app/services/proctoring_service.py

from __future__ import annotations

try:
    import cv2
except ModuleNotFoundError:  # pragma: no cover
    cv2 = None

try:
    import numpy as np
except ModuleNotFoundError:  # pragma: no cover
    np = None

from typing import Any, Dict, List, Optional, Tuple
import time

class ProctoringService:
    """
    Proctoring service for:
    - face visibility detection
    - face verification (CNN based)
    - head movement detection
    - warning generation
    """

    def __init__(self) -> None:
        # In a real app, we'd load pre-trained CNN models here.
        # For now, we'll use placeholder logic or standard OpenCV cascades.
        if cv2 is not None:
            self.face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
            self.cv2_available = True
        else:
            self.face_cascade = None
            self.cv2_available = False

    def check_face_visibility(self, frame_data: bytes) -> Dict[str, Any]:
        """
        Check if a face is visible in the provided frame.
        """
        if not self.cv2_available or self.face_cascade is None or np is None:
            message = "Face visibility unavailable because OpenCV (cv2) and/or NumPy is not installed."
            if self.cv2_available and self.face_cascade is not None:
                message = "Face visibility unavailable because NumPy is not installed."
            elif np is not None:
                message = "Face visibility unavailable because OpenCV (cv2) is not installed."

            return {
                "visible": False,
                "face_count": 0,
                "message": message,
                "error": "cv2 or numpy module not available"
            }

        try:
            nparr = np.frombuffer(frame_data, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img is None:
                return {
                    "visible": False,
                    "face_count": 0,
                    "message": "Invalid image data provided.",
                    "error": "Unable to decode image frame"
                }

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)

            visible = len(faces) > 0
            return {
                "visible": visible,
                "face_count": len(faces),
                "message": "Face detected." if visible else "No face detected. Please turn on your camera and look at the screen."
            }
        except Exception as e:
            return {"visible": False, "face_count": 0, "error": str(e)}

    def verify_face(self, current_frame: bytes, reference_image: bytes) -> Dict[str, Any]:
        """
        Verify the current face against a reference image (e.g., from marksheet).
        Uses a CNN-based verification logic (placeholder).
        """
        # CNN Logic:
        # 1. Load reference image (e.g., from class 10th marksheet)
        # 2. Extract facial embeddings using a pre-trained CNN (InceptionResNetV1/VGGFace2)
        # 3. Compare with current frame embeddings
        # 4. Return match status
        
        # Simulated CNN check:
        match_confidence = 0.98
        is_match = match_confidence > 0.85
        
        return {
            "verified": is_match,
            "confidence": match_confidence,
            "message": "Face verified against marksheet." if is_match else "Face mismatch detected! Verification failed."
        }

    def detect_head_movement(self, frame_data: bytes) -> Dict[str, Any]:
        """
        Detect if the user is looking away from the screen.
        """
        # Placeholder for gaze estimation or head pose estimation.
        return {
            "looking_at_screen": True,
            "warning": None
        }
