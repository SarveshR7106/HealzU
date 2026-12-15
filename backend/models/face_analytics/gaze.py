import numpy as np
from collections import deque

class GazeTracker:

    def __init__(self, history=30):

        self.history = deque(maxlen=history)

    def update(self, h, v):

        self.history.append((h, v))

    def stability(self):

        if len(self.history) < 5:
            return 100

        arr = np.array(self.history)

        std = np.mean(np.std(arr, axis=0))

        score = 100 - std * 250

        return max(0, min(100, score))

LEFT_IRIS = [474, 475, 476, 477]
RIGHT_IRIS = [469, 470, 471, 472]

LEFT_EYE_CORNERS = (33, 133)
RIGHT_EYE_CORNERS = (362, 263)

LEFT_EYE_TOP_BOTTOM = (159, 145)
RIGHT_EYE_TOP_BOTTOM = (386, 374)


# =====================================
# BASIC HELPERS
# =====================================

def centroid(points_list):

    arr = np.array(points_list)

    cx = np.mean(arr[:, 0])
    cy = np.mean(arr[:, 1])

    return (cx, cy)


# =====================================
# IRIS CENTERS
# =====================================

def get_left_iris_center(points):

    iris_points = [
        points[idx]
        for idx in LEFT_IRIS
    ]

    return centroid(iris_points)


def get_right_iris_center(points):

    iris_points = [
        points[idx]
        for idx in RIGHT_IRIS
    ]

    return centroid(iris_points)


# =====================================
# HORIZONTAL GAZE
# =====================================

def horizontal_gaze(points):

    left_iris = get_left_iris_center(points)
    right_iris = get_right_iris_center(points)

    left_eye_left = points[33]
    left_eye_right = points[133]

    right_eye_left = points[362]
    right_eye_right = points[263]

    # Eye widths
    left_width = abs(
        left_eye_right[0] -
        left_eye_left[0]
    )

    right_width = abs(
        right_eye_right[0] -
        right_eye_left[0]
    )

    # Prevent division by zero
    if left_width < 1:
        left_width = 1

    if right_width < 1:
        right_width = 1

    # Order by horizontal coordinate so gaze ratio works for raw and mirrored frames
    left_min_x = min(left_eye_left[0], left_eye_right[0])
    right_min_x = min(right_eye_left[0], right_eye_right[0])

    left_ratio = (
        left_iris[0] -
        left_min_x
    ) / left_width

    right_ratio = (
        right_iris[0] -
        right_min_x
    ) / right_width

    ratio = (
        left_ratio +
        right_ratio
    ) / 2

    # Clamp to a sensible range
    ratio = max(
        0.0,
        min(1.0, ratio)
    )

    return ratio


# =====================================
# VERTICAL GAZE
# =====================================

def vertical_gaze(points):

    left_iris = get_left_iris_center(points)
    right_iris = get_right_iris_center(points)

    left_top = points[159]
    left_bottom = points[145]

    right_top = points[386]
    right_bottom = points[374]

    
    left_height = abs(left_bottom[1] - left_top[1])

    right_height = abs(right_bottom[1] - right_top[1])

    if left_height < 1:
        left_height = 1

    if right_height < 1:
        right_height = 1

    left_min_y = min(left_top[1], left_bottom[1])
    right_min_y = min(right_top[1], right_bottom[1])

    left_ratio = (left_iris[1] - left_min_y) / left_height

    right_ratio = (right_iris[1] - right_min_y) / right_height

    ratio = (
        left_ratio + right_ratio
    ) / 2

    return max(0.0, min(1.0, ratio))


# =====================================
# GAZE DIRECTION
# =====================================

def gaze_direction(points):

    h = horizontal_gaze(points)

    v = vertical_gaze(points)

    direction = []

    # LEFT / RIGHT

    if h < 0.35:
        direction.append("LEFT")

    elif h > 0.65:
        direction.append("RIGHT")

    else:
        direction.append("CENTER")

    # UP / DOWN

    if v < 0.35:
        direction.append("UP")

    elif v > 0.65:
        direction.append("DOWN")

    return " ".join(direction)


# =====================================
# ATTENTION SCORE
# =====================================

def attention_score(points):

    h = horizontal_gaze(points)
    v = vertical_gaze(points)

    deviation = np.sqrt(
        (h - 0.5)**2 +
        (v - 0.5)**2
    )

    score = 100 - deviation * 180

    return max(0, min(100, score))

# =====================================
# GAZE OFFSET
# =====================================

def gaze_offset(points):

    h = horizontal_gaze(points)
    v = vertical_gaze(points)

    return np.sqrt(
        (h - 0.5)**2 +
        (v - 0.5)**2
    )


# =====================================
# MASTER FUNCTION
# =====================================

def extract_gaze_features(points):

    return {

        "GazeDirection":
            gaze_direction(points),

        "HorizontalGaze":
            horizontal_gaze(points),

        "VerticalGaze":
            vertical_gaze(points),

        "AttentionScore":
            attention_score(points),

        "LeftIris":
            get_left_iris_center(points),

        "RightIris":
            get_right_iris_center(points),

        "GazeOffset": 
            gaze_offset(points)
    }