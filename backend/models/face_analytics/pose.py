import cv2
import numpy as np
from collections import deque


class PoseSmoother:

    def __init__(self, window=5):

        self.pitch=deque(maxlen=window)
        self.yaw=deque(maxlen=window)
        self.roll=deque(maxlen=window)

    def smooth(self,p,y,r):

        self.pitch.append(p)
        self.yaw.append(y)
        self.roll.append(r)

        return (
            np.mean(self.pitch),
            np.mean(self.yaw),
            np.mean(self.roll)
        )
    

pose_smoother = PoseSmoother(window=5)

# =====================================
# FACE MODEL POINTS
# =====================================

# Canonical 3D model points in OpenCV camera coordinates (X right, Y down, Z back)
MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),          # Nose tip (lm 1)
    (0.0, 320.0, 90.0),       # Chin (lm 152)
    (-225.0, -105.0, 135.0),  # Left eye corner (lm 33)
    (225.0, -105.0, 135.0),   # Right eye corner (lm 263)
    (-150.0, 150.0, 110.0),   # Left mouth (lm 61)
    (150.0, 150.0, 110.0)     # Right mouth (lm 291)
], dtype=np.float64)


def get_model_points(points):
    """Return 3D model points aligned to raw or horizontally-mirrored image coords."""
    x_sign = -1.0 if points[33][0] > points[263][0] else 1.0
    model = MODEL_POINTS.copy()
    model[:, 0] *= x_sign
    return model


# =====================================
# REQUIRED LANDMARKS
# =====================================

LANDMARK_IDS = {
    "nose": 1,
    "chin": 152,
    "left_eye": 33,
    "right_eye": 263,
    "left_mouth": 61,
    "right_mouth": 291
}


# =====================================
# IMAGE POINTS
# =====================================

def get_image_points(points):

    return np.array([
        points[1],
        points[152],
        points[33],
        points[263],
        points[61],
        points[291]
    ], dtype=np.float64)


# =====================================
# HEAD POSE
# =====================================

def _empty_pose(camera_matrix, dist_coeffs):
    return {
        "Pitch": 0,
        "Yaw": 0,
        "Roll": 0,
        "HeadTilt": 0,
        "HeadDirection": "UNKNOWN",
        "HeadAttention": 0,
        "PoseMagnitude": 0,
        "PoseConfidence": 0,
        "RotationVector": None,
        "TranslationVector": None,
        "CameraMatrix": camera_matrix,
        "DistCoeffs": dist_coeffs,
    }


def compute_pose_metrics(
    pitch,
    yaw,
    roll,
    points,
    rotation_vector=None,
    translation_vector=None,
    camera_matrix=None,
    dist_coeffs=None,
):
    """Compute derived head-pose metrics from Euler angles."""
    direction = classify_head_direction(pitch, yaw)
    tilt = head_tilt(points)
    attention = head_attention_score(pitch, yaw, roll)
    pose_magnitude = float(np.sqrt(pitch**2 + yaw**2 + roll**2))
    pose_confidence = max(0.0, min(100.0, 100.0 - pose_magnitude))

    return {
        "Pitch": pitch,
        "Yaw": yaw,
        "Roll": roll,
        "HeadTilt": tilt,
        "HeadDirection": direction,
        "HeadAttention": attention,
        "PoseMagnitude": pose_magnitude,
        "PoseConfidence": pose_confidence,
        "RotationVector": rotation_vector,
        "TranslationVector": translation_vector,
        "CameraMatrix": camera_matrix,
        "DistCoeffs": dist_coeffs,
    }


def estimate_head_pose(points, frame_shape, smoother=None):

    h, w = frame_shape[:2]

    image_points = get_image_points(points)
    model_points = get_model_points(points)

    focal_length = w

    camera_matrix = np.array([
        [focal_length, 0, w / 2],
        [0, focal_length, h / 2],
        [0, 0, 1]
    ], dtype=np.float64)

    dist_coeffs = np.zeros((4, 1))

    try:
        success, rotation_vector, translation_vector = cv2.solvePnP(
            model_points,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_SQPNP
        )

        if not success or float(translation_vector[2][0]) <= 0:
            success, rotation_vector, translation_vector = cv2.solvePnP(
                model_points,
                image_points,
                camera_matrix,
                dist_coeffs,
                flags=cv2.SOLVEPNP_EPNP
            )

        if not success:
            return _empty_pose(camera_matrix, dist_coeffs)

    except cv2.error:
        return _empty_pose(camera_matrix, dist_coeffs)

    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rotation_matrix)

    # Negate X-axis rotation so tilting head UP yields positive pitch and DOWN yields negative pitch.
    pitch = -float(angles[0])
    yaw = float(angles[1])
    roll = float(angles[2])

    if smoother is not None:
        pitch, yaw, roll = smoother.smooth(pitch, yaw, roll)
        pitch = float(pitch)
        yaw = float(yaw)
        roll = float(roll)

    return compute_pose_metrics(
        pitch,
        yaw,
        roll,
        points,
        rotation_vector=rotation_vector,
        translation_vector=translation_vector,
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
    )


# =====================================
# HEAD DIRECTION
# =====================================

def classify_head_direction(pitch, yaw):

    if abs(pitch) <= 10 and abs(yaw) <= 10:
        return "CENTER"

    if abs(pitch) >= abs(yaw):
        return "UP" if pitch > 0 else "DOWN"

    return "LEFT" if yaw > 0 else "RIGHT"


# =====================================
# HEAD ATTENTION
# =====================================

def head_attention_score(
    pitch,
    yaw,
    roll
):

    deviation = np.sqrt(
        (pitch*0.8)**2 +
        (yaw*1.3)**2 +
        (roll*0.4)**2
    )

    score = 100 - deviation*2

    return max(0,min(100,score))

# =====================================
# HEAD TILT
# =====================================

def head_tilt(points):

    p1 = np.array(points[33])
    p2 = np.array(points[263])

    # Order left-to-right in image space so mirrored frames stay near 0 deg when level
    left_eye, right_eye = (p1, p2) if p1[0] <= p2[0] else (p2, p1)
    delta = right_eye - left_eye

    angle = np.degrees(
        np.arctan2(
            delta[1],
            delta[0]
        )
    )

    return float(angle)

# =====================================
# STABILITY
# =====================================

class HeadMotionTracker:

    def __init__(self):

        self.prev_pitch = None
        self.prev_yaw = None
        self.prev_roll = None

    def update(
        self,
        pitch,
        yaw,
        roll
    ):

        if self.prev_pitch is None:

            self.prev_pitch = pitch
            self.prev_yaw = yaw
            self.prev_roll = roll

            return 0

        angular_velocity = (

            abs(
                pitch -
                self.prev_pitch
            )

            +

            abs(
                yaw -
                self.prev_yaw
            )

            +

            abs(
                roll -
                self.prev_roll
            )

        )

        self.prev_pitch = pitch
        self.prev_yaw = yaw
        self.prev_roll = roll

        return angular_velocity