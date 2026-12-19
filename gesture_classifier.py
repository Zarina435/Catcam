from math import acos, degrees, hypot


MEME_FILES = {
    "side_eye_left": "left-side-eye.jpg",
    "side_eye_right": "right-side-eye.jpg",
    "judgy": "judgy.jpg",
    "laugh_and_point": "laugh-and-point.gif",
    "muehehe": "muehehe.jpg",
    "devastated": "devastated.jpg",
    "crash_out": "crash-out.png",
    "dance": "pokercat.jpg",
    "punch": "punch.jpg",
    "rockstar": "rockstar.jpg",
    "shhh": "shhh.jpg",
    "one_finger": "actually.jpg",
    "kidnap": "kidnap.png",
    "no_money": "no-money.jpg",
    "poker": "pokercat.jpg",
}

FINGER_JOINTS = ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))
FRAME_ASPECT_RATIO = 4 / 3


def _distance(first, second):
    return hypot(
        first.x - second.x,
        first.y - second.y,
        getattr(first, "z", 0.0) - getattr(second, "z", 0.0),
    )


def _visible(point):
    return point is not None and (
        not hasattr(point, "visibility")
        or point.visibility is None
        or point.visibility > 0.25
    )


def _hand_is_extended(hand, tip_index, joint_index):
    return _distance(hand[tip_index], hand[0]) > _distance(hand[joint_index], hand[0]) * 1.08


def _joint_angle(first, middle, last):
    first_vector = (
        (first.x - middle.x) * FRAME_ASPECT_RATIO,
        first.y - middle.y,
        (getattr(first, "z", 0.0) - getattr(middle, "z", 0.0))
        * FRAME_ASPECT_RATIO,
    )
    last_vector = (
        (last.x - middle.x) * FRAME_ASPECT_RATIO,
        last.y - middle.y,
        (getattr(last, "z", 0.0) - getattr(middle, "z", 0.0))
        * FRAME_ASPECT_RATIO,
    )
    first_length = hypot(*first_vector)
    last_length = hypot(*last_vector)
    if first_length == 0 or last_length == 0:
        return 0.0
    cosine = sum(a * b for a, b in zip(first_vector, last_vector)) / (
        first_length * last_length
    )
    return degrees(acos(max(-1.0, min(1.0, cosine))))


def _finger_angles(hand, joints):
    mcp, pip, dip, tip = joints
    return (
        _joint_angle(hand[mcp], hand[pip], hand[dip]),
        _joint_angle(hand[pip], hand[dip], hand[tip]),
    )


def _finger_is_extended(hand, joints):
    pip_angle, dip_angle = _finger_angles(hand, joints)
    return pip_angle >= 145 and dip_angle >= 125


def _finger_is_curled(hand, joints):
    pip_angle, dip_angle = _finger_angles(hand, joints)
    return pip_angle < 145 or dip_angle < 125


def _index_is_raised(hand):
    index_mcp, _, _, index_tip = FINGER_JOINTS[0]
    return (
        _finger_is_extended(hand, FINGER_JOINTS[0])
        and hand[index_tip].y < hand[index_mcp].y - 0.015
    )


def _is_fist(hand):
    curled_fingers = sum(
        _finger_is_curled(hand, joints) for joints in FINGER_JOINTS
    )
    thumb_and_pinky_extended = (
        _hand_is_extended(hand, 4, 3)
        and _hand_is_extended(hand, 20, 18)
    )
    return (
        curled_fingers >= 3
        and not _index_is_raised(hand)
        and not thumb_and_pinky_extended
    )


def _is_open_palm(hand):
    return (
        all(_finger_is_extended(hand, joints) for joints in FINGER_JOINTS)
        and _hand_is_extended(hand, 4, 3)
    )


def _is_index_up(hand):
    return (
        _index_is_raised(hand)
        and sum(_finger_is_curled(hand, joints) for joints in FINGER_JOINTS[1:]) >= 2
    )


def _face_data(face, pose):
    if face and len(face) > 263:
        eye_center = (
            (face[33].x + face[263].x) / 2,
            (face[33].y + face[263].y) / 2,
        )
        nose = face[1]
        mouth = (
            (face[13].x + face[14].x) / 2,
            (face[13].y + face[14].y) / 2,
        )
        xs = [point.x for point in face]
        ys = [point.y for point in face]
        width = max(max(xs) - min(xs), abs(face[33].x - face[263].x))
        height = max(ys) - min(ys)
        center = ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2)
        return center, width, height, eye_center, nose, mouth

    if pose and len(pose) > 8 and _visible(pose[0]):
        nose = pose[0]
        ears = [point for point in (pose[7], pose[8]) if _visible(point)]
        width = abs(ears[0].x - ears[1].x) * 1.6 if len(ears) == 2 else 0.16
        center = (nose.x, nose.y - width * 0.15)
        return center, max(width, 0.10), width * 1.35, None, nose, None

    return None, 0.16, 0.22, None, None, None


def _palm_center(hand):
    palm_points = (hand[0], hand[5], hand[9], hand[13], hand[17])
    return (
        sum(point.x for point in palm_points) / len(palm_points),
        sum(point.y for point in palm_points) / len(palm_points),
    )


def _hand_near_face(hand, face_center, face_width, max_distance=0.46):
    if face_center is None:
        return False
    palm_x, palm_y = _palm_center(hand)
    return hypot(palm_x - face_center[0], palm_y - face_center[1]) < face_width * max_distance


def _hand_covers_face(hand, face_center, face_width, face_height):
    if face_center is None:
        return False
    palm_x, palm_y = _palm_center(hand)
    return (
        abs(palm_x - face_center[0]) < face_width * 0.62
        and abs(palm_y - face_center[1]) < max(face_height * 0.55, face_width * 0.45)
    )


def _head_is_down(pose, face_data):
    if pose and len(pose) > 24 and all(_visible(pose[index]) for index in (0, 11, 12)):
        shoulder_y = (pose[11].y + pose[12].y) / 2
        return shoulder_y - pose[0].y < 0.12

    _, _, face_height, eye_center, nose, _ = face_data
    return (
        eye_center is not None
        and nose is not None
        and nose.y - eye_center[1] > face_height * 0.38
    )


def _mouth_is_open(blendshapes):
    if not blendshapes:
        return False
    for category in blendshapes:
        if category.category_name == "jawOpen":
            return category.score >= 0.48
    return False


def classify_result(result):
    hands = [
        hand
        for hand in (result.left_hand_landmarks, result.right_hand_landmarks)
        if hand
    ]
    return classify_gesture(
        result.pose_landmarks or None,
        result.face_landmarks or None,
        hands,
        result.face_blendshapes,
    )


def classify_gesture(pose, face, hands, blendshapes):
    hands = [hand for hand in hands if hand and len(hand) >= 21]
    face_data = _face_data(face, pose)
    face_center, face_width, face_height, eye_center, nose, mouth = face_data
    fists = [hand for hand in hands if _is_fist(hand)]
    open_palms = [hand for hand in hands if _is_open_palm(hand)]

    if len(hands) == 2 and all(_index_is_raised(hand) for hand in hands):
        fingertip_gap = _distance(hands[0][8], hands[1][8])
        mcp_gap = _distance(hands[0][5], hands[1][5])
        if fingertip_gap < max(0.04, mcp_gap * 0.35):
            return "muehehe"

    if (
        len(fists) == 2
        and _hand_near_face(fists[0], face_center, face_width, 1.35)
        and _hand_near_face(fists[1], face_center, face_width, 1.35)
    ):
        return "crash_out"

    if mouth is not None and any(
        _is_index_up(hand)
        and hypot(hand[8].x - mouth[0], hand[8].y - mouth[1]) < face_width * 0.22
        for hand in hands
    ):
        return "shhh"

    if len(hands) == 2 and pose and len(pose) > 16 and _visible(pose[0]):
        wrists = (hands[0][0], hands[1][0])
        if all(wrist.y < pose[0].y - 0.035 for wrist in wrists):
            return "devastated"

    if len(open_palms) == 2:
        wrist_heights = (open_palms[0][0].y, open_palms[1][0].y)
        if abs(wrist_heights[0] - wrist_heights[1]) >= 0.20:
            return "dance"

    for hand in hands:
        thumb_extended = _hand_is_extended(hand, 4, 3)
        pinky_extended = _hand_is_extended(hand, 20, 18)
        curled_middle = sum(
            _finger_is_curled(hand, joints)
            for joints in FINGER_JOINTS[:3]
        ) >= 2
        if thumb_extended and pinky_extended and curled_middle:
            return "rockstar"

    for hand in hands:
        if _is_index_up(hand) and not _hand_near_face(hand, face_center, face_width, 0.55):
            return "one_finger"

    if any(_hand_covers_face(hand, face_center, face_width, face_height) for hand in hands):
        return "kidnap"

    if _mouth_is_open(blendshapes) and hands:
        return "laugh_and_point"

    if len(fists) == 1:
        return "punch"

    for hand in open_palms:
        palm_x, palm_y = _palm_center(hand)
        away_from_face = (
            face_center is not None
            and hypot(palm_x - face_center[0], palm_y - face_center[1]) > face_width * 0.55
        )
        closer_to_camera = (
            nose is not None
            and getattr(hand[9], "z", 0.0) < getattr(nose, "z", 0.0) - 0.06
        )
        if away_from_face or closer_to_camera:
            return "no_money"

    if not hands and _head_is_down(pose, face_data):
        return "judgy"

    if eye_center is not None and nose is not None:
        eye_span = abs(face[33].x - face[263].x)
        if eye_span > 0 and abs(nose.x - eye_center[0]) / eye_span > 0.18:
            return "side_eye_left" if nose.x < eye_center[0] else "side_eye_right"

    return "poker"
