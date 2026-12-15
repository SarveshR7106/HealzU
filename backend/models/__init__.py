"""
Optional model weights and custom teammate model plugins.

Teammate integration for the custom face pre-trained model:
Create `backend/models/face_custom.py` with:
    def predict_face(bgr_frame) -> dict:
        return {"face_distress_score": 0.0, "dominant_expression": "neutral"}
"""
