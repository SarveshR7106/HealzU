import numpy as np
import math


def midpoint(p1, p2):

    return (

        np.asarray(p1, dtype=np.float32) +

        np.asarray(p2, dtype=np.float32)

    ) / 2


def landmark_mean(points, indices):

    return np.mean(

        np.asarray(

            [points[i] for i in indices],

            dtype=np.float32

        ),

        axis=0

    )
# =====================================
# BASIC GEOMETRY
# =====================================

LEFT_EYE = [
    33,133,160,159,158,157,
    173,144,145,153,154,155
]

RIGHT_EYE = [
    362,263,385,386,387,388,
    466,373,374,380,381,382
]

LEFT_BROW = [
    70,63,105,66,107
]

RIGHT_BROW = [
    336,296,334,293,300
]

def distance(p1, p2):
    """
    Euclidean distance between 2 points
    """

    p1 = np.array(p1)
    p2 = np.array(p2)

    return np.linalg.norm(p1 - p2)

# =====================================
# EYE ASPECT RATIO (EAR)
# =====================================

def eye_aspect_ratio(points):

    # LEFT EYE

    left_horizontal = distance(
        points[33],
        points[133]
    )

    if left_horizontal < 1e-6:
        left_horizontal = 1e-6

    left_vertical1 = distance(
        points[159],
        points[145]
    )

    left_vertical2 = distance(
        points[160],
        points[144]
    )

    left_ear = (
        left_vertical1 + left_vertical2
    ) / (2 * left_horizontal)


    # RIGHT EYE

    right_horizontal = distance(
        points[362],
        points[263]
    )

    if right_horizontal < 1e-6:
        right_horizontal = 1e-6
    
    right_vertical1 = distance(
        points[386],
        points[374]
    )

    right_vertical2 = distance(
        points[387],
        points[373]
    )

    right_ear = (
        right_vertical1 + right_vertical2
    ) / (2 * right_horizontal)

    return (left_ear + right_ear) / 2


# =====================================
# MOUTH ASPECT RATIO
# =====================================

def mouth_aspect_ratio(points):

    mouth_width = distance(
        points[61],
        points[291]
    )

    if mouth_width < 1e-6:
        mouth_width = 1e-6

    mouth_height = distance(
        points[13],
        points[14]
    )

    return mouth_height / mouth_width


# =====================================
# SMILE SCORE
# =====================================

def smile_score(points):

    mouth_width = distance(
        points[61],
        points[291]
    )

    face_width = distance(
        points[234],
        points[454]
    )
    if face_width < 1e-6:
        face_width = 1e-6

    return mouth_width / face_width


# =====================================
# EYEBROW RAISE
# =====================================

def eyebrow_raise(points):

    left = distance(
        points[70],
        points[159]
    )

    right = distance(
        points[300],
        points[386]
    )

    face_h = face_height(points)

    if face_h < 1e-6:
        face_h = 1e-6

    return (
        (left + right) / 2
    ) / face_h

# =====================================
# CHEEK LIFT
# =====================================

def cheek_lift(points):

    face_h = face_height(points)

    if face_h < 1e-6:
        face_h = 1e-6

    left = distance(
        points[50],
        points[61]
    )

    right = distance(
        points[280],
        points[291]
    )

    return (
        (left + right) / 2
    ) / face_h

# =====================================
# EYE OPENNESS
# =====================================

def eye_openness(points):

    left = distance(
        points[159],
        points[145]
    )

    right = distance(
        points[386],
        points[374]
    )

    face_h = face_height(points)

    if face_h < 1e-6:
        face_h = 1e-6

    return (
        (left + right) / 2) / face_h

# =====================================
# MOUTH OPENNESS
# =====================================

def mouth_openness(points):

    face_h = face_height(points)

    if face_h < 1e-6:
        face_h = 1e-6

    return (
        distance(points[13], points[14])
        / face_h
    )

# =====================================
# FACE WIDTH
# =====================================

def face_width(points):

    return distance(
        points[234],
        points[454]
    )


# =====================================
# FACE HEIGHT
# =====================================

def face_height(points):

    return distance(
        points[10],
        points[152]
    )


# =====================================
# FACE RATIO
# =====================================

def face_ratio(points):

    width = face_width(points)

    if width < 1e-6:
        width = 1e-6

    height = face_height(points)

    return height / width

def glabella_compression(points):

    face_w = face_width(points)

    if face_w < 1e-6:
        face_w = 1e-6

    return (
        distance(points[107], points[336])
        / face_w
    )

def inner_brow_raise(points):

    left = distance(
        points[55],
        points[168]
    )

    right = distance(
        points[285],
        points[168]
    )

    face_h = face_height(points)

    if face_h < 1e-6:
        face_h = 1e-6

    return (
        (left + right) / 2) / face_h

def nose_bridge_width(points):

    face_w = face_width(points)

    if face_w < 1e-6:
        face_w = 1e-6

    return (
        distance(points[193], points[417])/ face_w
    )

def mouth_corner_depression(points):

    face_h = face_height(points)

    if face_h < 1e-6:
        face_h = 1e-6

    mouth_center = points[13]

    left_drop = (
        mouth_center[1] -
        points[61][1]
    )

    right_drop = (
        mouth_center[1] -
        points[291][1]
    )

    return (
        (left_drop + right_drop) / 2
    ) / face_h

def eye_mouth_ratio(points):

    eye_center = (

        np.array(points[33]) +
        np.array(points[263])

    ) / 2

    mouth_center = (

        np.array(points[13]) +
        np.array(points[14])

    ) / 2

    eye_to_mouth = distance(
        eye_center,
        mouth_center
    )

    face_h = face_height(points)

    if face_h < 1e-6:
        face_h = 1e-6

    return eye_to_mouth / face_h

# =====================================
# JAW OPENING ANGLE
# =====================================

def jaw_opening_angle(points):

    left = np.array(
        points[61],
        dtype=np.float64
    )

    chin = np.array(
        points[152],
        dtype=np.float64
    )

    right = np.array(
        points[291],
        dtype=np.float64
    )

    v1 = left - chin
    v2 = right - chin

    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)

    if norm1 < 1e-6 or norm2 < 1e-6:
        return 0.0

    cosine = np.dot(v1, v2) / (norm1 * norm2)

    cosine = np.clip(
        cosine,
        -1.0,
        1.0
    )

    angle = np.degrees(
        np.arccos(cosine)
    )

    return angle

def euclidean(p1, p2):

    return np.linalg.norm(np.array(p1) - np.array(p2))

def angle_between(p1, p2, p3):

    p1 = np.array(p1, dtype=np.float32)
    p2 = np.array(p2, dtype=np.float32)
    p3 = np.array(p3, dtype=np.float32)

    v1 = p1 - p2
    v2 = p3 - p2

    cosine = np.dot(v1, v2) / (
        (np.linalg.norm(v1) * np.linalg.norm(v2)) + 1e-6
    )

    cosine = np.clip(cosine, -1.0, 1.0)

    return np.degrees(np.arccos(cosine))

def left_ear(points):

    A = euclidean(points[160], points[144])

    B = euclidean(points[158], points[153])

    C = euclidean(points[33], points[133])

    return (A + B) / (2 * C + 1e-6)

def right_ear(points):

    A = euclidean(points[385], points[380])

    B = euclidean(points[387], points[373])

    C = euclidean(points[362], points[263])

    return (A + B) / (2 * C + 1e-6)

def ear_difference(left, right):

    return abs(left - right)

def inter_eye_distance(points):

    left = landmark_mean(

        points,

        LEFT_EYE

    )

    right = landmark_mean(

        points,

        RIGHT_EYE

    )

    return euclidean(

        left,

        right

    )

def left_eyebrow_raise(points):

    brow = landmark_mean(points, LEFT_BROW)

    eye = midpoint(
    points[33],
    points[133]
    )

    return euclidean(
        brow,
        eye
    )


def right_eyebrow_raise(points):

    brow = landmark_mean(points, RIGHT_BROW)

    eye = midpoint(
        points[362],
        points[263]
    )

    return euclidean(
        brow,
        eye
    )

def eyebrow_difference(left, right):

    return abs(left - right)

def eyebrow_angle(points):

    left_angle = angle_between(

        points[70],

        points[105],

        points[107]

    )

    right_angle = angle_between(

        points[300],

        points[334],

        points[336]

    )

    return (left_angle + right_angle) / 2


def upper_lip_thickness(points):

    return euclidean(

        points[0],

        points[13]

    )

def lower_lip_thickness(points):

    return euclidean(

        points[14],

        points[17]

    )

def mouth_width(points):

    return euclidean(

        points[61],

        points[291]

    )

def mouth_height(points):

    return euclidean(

        points[13],

        points[14]

    )

def mouth_curvature(points):

    center = midpoint(

        points[13],

        points[14]

    )

    left = np.asarray(

        points[61],

        dtype=np.float32

    )

    right = np.asarray(

        points[291],

        dtype=np.float32

    )

    return (

        (center[1] - left[1]) +

        (center[1] - right[1])

    ) / 2


def smile_asymmetry(points):

    center = midpoint(

        points[13],

        points[14]

    )

    left = abs(

        center[1] -

        np.asarray(points[61], dtype=np.float32)[1]

    )

    right = abs(

        center[1] -

        np.asarray(points[291], dtype=np.float32)[1]

    )

    return abs(

        left - right

    )

def lip_corner_angle(points):

    return angle_between(

        points[61],

        points[13],

        points[291]

    )

def nose_width(points):

    return euclidean(

        points[129],

        points[358]

    )

def nose_length(points):

    return euclidean(

        points[6],

        points[1]

    )

def nose_to_mouth_distance(points):

    mouth_center = midpoint(
    points[13],
    points[14]
    )

    return euclidean(

        points[1],

        mouth_center

    )


def nose_to_eye_distance(points):

    left_eye = landmark_mean(
    points,
    LEFT_EYE
    )

    right_eye = landmark_mean(
    points,
    RIGHT_EYE
    )

    nose = points[1]

    left = euclidean(

        nose,

        left_eye

    )

    right = euclidean(

        nose,

        right_eye

    )

    return (left + right) / 2

def jaw_width(points):

    return euclidean(

        points[172],

        points[397]

    )

def chin_angle(points):

    return angle_between(

        points[172],

        points[152],

        points[397]

    )

def forehead_ratio(points):

    forehead = euclidean(

        points[10],

        points[9]

    )

    face = face_height(points)

    return forehead / (face + 1e-6)

def mouth_symmetry(points):

    center = midpoint(

        points[13],

        points[14]

    )

    left = euclidean(
    points[61],
    center
    )

    right = euclidean(
    points[291],
    center
    )

    return abs(

        left - right

    )


def eyebrow_symmetry(points):

    left = left_eyebrow_raise(points)

    right = right_eyebrow_raise(points)

    return abs(

        left - right

    )


def cheek_symmetry(points):

    nose = points[1]

    left = euclidean(
    nose,
    points[234]
    )

    right = euclidean(
    nose,
    points[454]
    )

    return abs(

        left - right

    )


def jaw_symmetry(points):

    chin = points[152]

    left = euclidean(
    chin,
    points[172]
    )

    right = euclidean(
    chin,
    points[397]
    )

    return abs(

        left - right

    )

def eye_width_ratio(points):

    left = euclidean(
        points[33],
        points[133]
    )

    right = euclidean(
        points[362],
        points[263]
    )

    return left / (right + 1e-6)

def mouth_shape_ratio(points):

    width = mouth_width(points)

    height = mouth_height(points)

    return width / (height + 1e-6)

def nose_chin_ratio(points):

    nose = nose_length(points)

    chin = euclidean(
        points[1],
        points[152]
    )

    return nose / (chin + 1e-6)

def facial_compactness(points):

    width = face_width(points)

    height = face_height(points)

    return width / (height + 1e-6)


def eye_openness_normalized(points):

    eye = eye_openness(points)

    face = face_height(points)

    return eye / (face + 1e-6)

def mouth_openness_normalized(points):

    mouth = mouth_openness(points)

    jaw = jaw_width(points)

    return mouth / (jaw + 1e-6)

def eyebrow_raise_normalized(points):

    brow = eyebrow_raise(points)

    left_eye = euclidean(
        points[33],
        points[133]
    )

    right_eye = euclidean(
        points[362],
        points[263]
    )

    eye_size = (left_eye + right_eye) / 2

    return brow / (eye_size + 1e-6)

def smile_normalized(points):

    smile = smile_score(points)

    width = mouth_width(points)

    return smile / (width + 1e-6)


# =====================================
# FEATURE VECTOR
# =====================================

def extract_features(points):

    ear = eye_aspect_ratio(points)

    mar = mouth_aspect_ratio(points)

    smile = smile_score(points)

    brow = eyebrow_raise(points)

    cheek = cheek_lift(points)

    eye_open = eye_openness(points)

    mouth_open = mouth_openness(points)

    eyeOpenNorm = eye_openness_normalized(points)

    mouthOpenNorm = mouth_openness_normalized(points)

    browNorm = eyebrow_raise_normalized(points)

    smileNorm = smile_normalized(points)

    ratio = face_ratio(points)

    glabella = glabella_compression(points)

    brow_raise = inner_brow_raise(points)

    mouth_corner = mouth_corner_depression(points)

    jaw_angle = jaw_opening_angle(points)

    faceHeight = face_height(points)

    jawWidth = jaw_width(points)

    foreheadRatio = forehead_ratio(points)

    nose_bridge = nose_bridge_width(points)

    noseWidth = nose_width(points)

    noseMouth = nose_to_mouth_distance(points)

    noseEye = nose_to_eye_distance(points)

    eye_mouth = eye_mouth_ratio(points)

    leftBrow = left_eyebrow_raise(points)

    rightBrow = right_eyebrow_raise(points)

    upperLip = upper_lip_thickness(points)

    lowerLip = lower_lip_thickness(points)

    mouthWidth = mouth_width(points)

    mouthHeight = mouth_height(points)

    mouthCurve = mouth_curvature(points)

    mouthSym = mouth_symmetry(points)

    browSym = eyebrow_symmetry(points)

    cheekSym = cheek_symmetry(points)

    jawSym = jaw_symmetry(points)

    eyeRatio = eye_width_ratio(points)

    mouthShape = mouth_shape_ratio(points)

    noseChin = nose_chin_ratio(points)

    compactness = facial_compactness(points)

    lipAngle = lip_corner_angle(points)

    return {

    "EAR": ear,
    "MAR": mar,
    "Smile": smile,
    "Eyebrow": brow,
    "Cheek": cheek,
    "EyeOpen": eye_open,

    "EyeEARDifference": ear_difference(
        left_ear(points),
        right_ear(points)
    ),

    "InterEyeDistance": inter_eye_distance(points),

    "LeftEyebrowRaise": leftBrow,
    "RightEyebrowRaise": rightBrow,

    "EyebrowDifference": eyebrow_difference(
        leftBrow,
        rightBrow
    ),

    "EyebrowAngle": eyebrow_angle(points),

    "MouthOpen": mouth_open,

    "EyeOpenNormalized": eyeOpenNorm,
    "MouthOpenNormalized": mouthOpenNorm,
    "EyebrowRaiseNormalized": browNorm,
    "SmileNormalized": smileNorm,

    "UpperLipThickness": upperLip,
    "LowerLipThickness": lowerLip,
    "MouthWidth": mouthWidth,
    "MouthHeight": mouthHeight,
    "MouthCurvature": mouthCurve,

    "MouthSymmetry": mouthSym,
    "EyebrowSymmetry": browSym,
    "CheekSymmetry": cheekSym,
    "JawSymmetry": jawSym,

    "EyeWidthRatio": eyeRatio,
    "MouthShapeRatio": mouthShape,
    "NoseChinRatio": noseChin,
    "FacialCompactness": compactness,

    "LipCornerAngle": lipAngle,

    "JawAngle": jaw_angle,
    "FaceHeight": faceHeight,
    "JawWidth": jawWidth,
    "ForeheadRatio": foreheadRatio,

    "FaceRatio": ratio,

    "Glabella": glabella,
    "InnerBrowRaise": brow_raise,
    "MouthCornerDrop": mouth_corner,

    "NoseBridge": nose_bridge,
    "NoseWidth": noseWidth,
    "NoseMouthDistance": noseMouth,
    "NoseEyeDistance": noseEye,

    "EyeMouthRatio": eye_mouth

}

