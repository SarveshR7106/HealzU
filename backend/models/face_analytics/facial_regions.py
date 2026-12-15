import cv2
import numpy as np

# =========================
# EYES
# =========================

LEFT_EYE = [
    33,133,160,159,158,157,
    173,144,145,153,154,155
]

RIGHT_EYE = [
    362,263,385,386,387,388,
    466,373,374,380,381,382
]
# =========================
# IRIS
# =========================

LEFT_IRIS = [474,475,476,477]
RIGHT_IRIS = [469,470,471,472]

# =========================
# EYEBROWS
# =========================

LEFT_EYEBROW = [
    70,63,105,66,107
]

RIGHT_EYEBROW = [
    336,296,334,293,300
]

# =========================
# LIPS
# =========================

OUTER_LIPS = [
    61,146,91,181,84,17,314,405,
    321,375,291,308,324,318,402,
    317,14,87,178,88,95,185,40,
    39,37,0,267,269,270,409
]

INNER_LIPS = [
    78,95,88,178,87,14,317,402,
    318,324,308,415,310,311,312,
    13,82,81,80,191
]

# =========================
# CHEEKS
# =========================

LEFT_CHEEK = [
    50,101,118,117,123
]

RIGHT_CHEEK = [
    280,330,347,346,352
]

# =========================
# FOREHEAD
# =========================

FOREHEAD = [
    10,67,103,109,
    338,297,332
]

# =========================
# JAWLINE
# =========================

JAWLINE = [
    152,148,176,149,150,
    136,172,58,132,93,
    234,127,162,21,54,
    103,67,109,10,338,
    297,332,284,251,389,
    356,454,323,361,288,
    397,365,379,378,400,
    377
]

# =========================
# GLABELLA
# =========================
GLABELLA = [
    168,
    193,
    417,
    9
]

# =========================
# NOSE BRIDGE
# =========================

NOSE_BRIDGE = [
    168,
    6,
    197,
    195,
    5
]

# =========================
# MOUTH CORNERS
# =========================

MOUTH_CORNERS = [
    61,
    291
]


# =========================
# REGIONS
# =========================
REGIONS = {
    "LEFT_EYE": LEFT_EYE,
    "RIGHT_EYE": RIGHT_EYE,
    "LEFT_IRIS": LEFT_IRIS,
    "RIGHT_IRIS": RIGHT_IRIS,
    "LEFT_EYEBROW": LEFT_EYEBROW,
    "RIGHT_EYEBROW": RIGHT_EYEBROW,
    "OUTER_LIPS": OUTER_LIPS,
    "INNER_LIPS": INNER_LIPS,
    "LEFT_CHEEK": LEFT_CHEEK,
    "RIGHT_CHEEK": RIGHT_CHEEK,
    "FOREHEAD": FOREHEAD,
    "JAWLINE": JAWLINE,
    "GLABELLA":GLABELLA,
    "NOSE_BRIDGE":NOSE_BRIDGE,
    "MOUTH_CORNERS":MOUTH_CORNERS

}

# =========================
# HELPERS
# =========================

def draw_landmark_ids(
    frame,
    points,
    landmark_ids
):

    for idx in landmark_ids:

        if idx not in points:
            continue

        x = int(points[idx][0])
        y = int(points[idx][1])

        cv2.circle(
            frame,
            (x, y),
            3,
            (0,0,255),
            -1
        )

        cv2.putText(
            frame,
            str(idx),
            (x+5, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255,255,255),
            1
        )

def validate_landmarks(points):

    return len(points) >= 478

def convert_landmarks(face_landmarks, width, height):
    """
    Converts MediaPipe normalized landmarks
    into pixel coordinates.
    """

    points = {}

    for idx, lm in enumerate(face_landmarks):

        x = (lm.x * width)
        y = (lm.y * height)

        points[idx] = (x, y)

    return points


def get_region_points(points, region):
    """
    Extract coordinates from region list
    """

    return [
        points[idx]
        for idx in region
        if idx in points
    ]


def centroid(region_points):

    if len(region_points) == 0:
        return (0, 0)

    arr = np.array(region_points)

    cx = float(np.mean(arr[:, 0]))
    cy = float(np.mean(arr[:, 1]))

    return (cx, cy)


def draw_region(
    frame,
    points,
    region,
    color=(0,255,0),
    radius=1
):

    for idx in region:

        if idx not in points:
            continue

        x = int(round(points[idx][0]))
        y = int(round(points[idx][1]))

        cv2.circle(
            frame,
            (x, y),
            radius,
            color,
            -1
        )


def draw_all_landmarks(
    frame,
    points,
    color=(0,255,0)
):

    for _, point in points.items():

        x = int(round(point[0]))
        y = int(round(point[1]))

        cv2.circle(
            frame,
            (x, y),
            1,
            color,
            -1
        )