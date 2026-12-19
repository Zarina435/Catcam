import unittest
from types import SimpleNamespace

from gesture_classifier import MEME_FILES, classify_gesture, classify_result


class Landmark:
    def __init__(self, x, y, z=0.0):
        self.x = x
        self.y = y
        self.z = z
        self.visibility = 0.95


class Category:
    def __init__(self, name, score):
        self.category_name = name
        self.score = score


def make_face(yaw=0.0):
    landmarks = [Landmark(0.5, 0.45) for _ in range(468)]
    landmarks[33] = Landmark(0.42, 0.42)
    landmarks[263] = Landmark(0.58, 0.42)
    landmarks[1] = Landmark(0.5 + yaw, 0.47)
    landmarks[13] = Landmark(0.5, 0.52)
    landmarks[14] = Landmark(0.5, 0.53)
    landmarks[10] = Landmark(0.4, 0.35)
    landmarks[152] = Landmark(0.5, 0.62)
    return landmarks


def make_pose(nose_y=0.25):
    landmarks = [Landmark(0.5, 0.5) for _ in range(33)]
    landmarks[0] = Landmark(0.5, nose_y)
    landmarks[7] = Landmark(0.45, 0.27)
    landmarks[8] = Landmark(0.55, 0.27)
    landmarks[11] = Landmark(0.44, 0.4)
    landmarks[12] = Landmark(0.56, 0.4)
    landmarks[15] = Landmark(0.44, 0.4)
    landmarks[16] = Landmark(0.56, 0.4)
    return landmarks


def make_hand(center_x, center_y, mode="open"):
    landmarks = [Landmark(center_x, center_y) for _ in range(21)]
    extended = {
        "open": {"index", "middle", "ring", "pinky"},
        "index": {"index"},
        "shaka": {"pinky"},
        "fist": set(),
    }[mode]
    fingers = (
        ("index", 5, 6, 8, -0.06),
        ("middle", 9, 10, 12, -0.02),
        ("ring", 13, 14, 16, 0.03),
        ("pinky", 17, 18, 20, 0.07),
    )
    for name, mcp, pip, tip, horizontal_offset in fingers:
        landmarks[mcp] = Landmark(center_x + horizontal_offset, center_y - 0.05)
        landmarks[pip] = Landmark(center_x + horizontal_offset, center_y - 0.13)
        if name in extended:
            landmarks[tip - 1] = Landmark(center_x + horizontal_offset, center_y - 0.19)
            landmarks[tip] = Landmark(center_x + horizontal_offset, center_y - 0.25)
        else:
            landmarks[tip - 1] = Landmark(center_x + horizontal_offset + 0.04, center_y - 0.12)
            landmarks[tip] = Landmark(center_x + horizontal_offset + 0.05, center_y - 0.04)
    landmarks[2] = Landmark(center_x + 0.04, center_y - 0.02)
    landmarks[3] = Landmark(center_x + 0.08, center_y - 0.04)
    landmarks[4] = Landmark(center_x + 0.14, center_y - 0.04)
    if mode in ("fist", "index"):
        landmarks[3] = Landmark(center_x + 0.04, center_y - 0.03)
        landmarks[4] = Landmark(center_x + 0.03, center_y - 0.04)
    return landmarks


class GestureClassifierTests(unittest.TestCase):
    def test_gesture_landmark_examples(self):
        face = make_face()
        shhh_hand = make_hand(0.5, 0.78, "index")
        shhh_hand[8] = Landmark(0.5, 0.52)
        left_index = make_hand(0.49, 0.7, "index")
        right_index = make_hand(0.51, 0.7, "index")
        left_index[8] = Landmark(0.49, 0.35)
        right_index[8] = Landmark(0.51, 0.35)

        cases = (
            ("poker", None, None, (), None),
            ("kidnap", make_pose(), face, (make_hand(0.5, 0.55),), None),
            (
                "laugh_and_point",
                make_pose(),
                face,
                (make_hand(0.8, 0.7, "fist"),),
                [Category("jawOpen", 0.8)],
            ),
            ("shhh", make_pose(), face, (shhh_hand,), None),
            ("muehehe", make_pose(), face, (left_index, right_index), None),
            ("devastated", make_pose(0.45), face, (make_hand(0.4, 0.1), make_hand(0.6, 0.1)), None),
            ("crash_out", make_pose(), face, (make_hand(0.42, 0.42, "fist"), make_hand(0.58, 0.42, "fist")), None),
            ("dance", make_pose(), face, (make_hand(0.4, 0.15), make_hand(0.6, 0.75)), None),
            ("rockstar", make_pose(), face, (make_hand(0.8, 0.7, "shaka"),), None),
            ("one_finger", make_pose(), face, (make_hand(0.9, 0.7, "index"),), None),
            ("punch", make_pose(), face, (make_hand(0.9, 0.7, "fist"),), None),
            ("no_money", make_pose(), face, (make_hand(0.95, 0.7),), None),
            ("judgy", make_pose(0.34), None, (), None),
            ("side_eye_right", make_pose(), make_face(0.04), (), None),
        )

        for expected, pose, face_landmarks, hands, blendshapes in cases:
            with self.subTest(expected=expected):
                self.assertEqual(
                    classify_gesture(pose, face_landmarks, hands, blendshapes),
                    expected,
                )

    def test_dance_uses_the_selected_fallback_image(self):
        self.assertEqual(MEME_FILES["dance"], "pokercat.jpg")

    def test_muehehe_takes_priority_when_fingertips_touch_near_lips(self):
        face = make_face()
        left_index = make_hand(0.49, 0.7, "index")
        right_index = make_hand(0.51, 0.7, "index")
        left_index[5:9] = [
            Landmark(0.42, 0.7),
            Landmark(0.45, 0.61),
            Landmark(0.47, 0.56),
            Landmark(0.49, 0.52),
        ]
        right_index[5:9] = [
            Landmark(0.58, 0.7),
            Landmark(0.55, 0.61),
            Landmark(0.53, 0.56),
            Landmark(0.51, 0.52),
        ]

        self.assertEqual(
            classify_gesture(make_pose(), face, (left_index, right_index), None),
            "muehehe",
        )

    def test_muehehe_does_not_require_other_fingers_to_be_curled(self):
        face = make_face()
        left_hand = make_hand(0.42, 0.7, "open")
        right_hand = make_hand(0.58, 0.7, "open")
        left_hand[5:9] = [
            Landmark(0.38, 0.68),
            Landmark(0.42, 0.60),
            Landmark(0.46, 0.55),
            Landmark(0.49, 0.52),
        ]
        right_hand[5:9] = [
            Landmark(0.62, 0.68),
            Landmark(0.58, 0.60),
            Landmark(0.54, 0.55),
            Landmark(0.51, 0.52),
        ]

        self.assertEqual(
            classify_gesture(make_pose(), face, (left_hand, right_hand), None),
            "muehehe",
        )

    def test_kidnap_detects_a_hand_covering_the_face_even_if_not_open(self):
        self.assertEqual(
            classify_gesture(
                make_pose(),
                make_face(),
                (make_hand(0.5, 0.48, "fist"),),
                None,
            ),
            "kidnap",
        )

    def test_crash_out_detects_two_curled_fists_near_the_face(self):
        fists = (make_hand(0.42, 0.42, "fist"), make_hand(0.58, 0.42, "fist"))

        self.assertEqual(
            classify_gesture(make_pose(), make_face(), fists, None),
            "crash_out",
        )

    def test_two_shaka_hands_near_the_face_are_not_crash_out(self):
        shaka_hands = (make_hand(0.42, 0.42, "shaka"), make_hand(0.58, 0.42, "shaka"))

        self.assertEqual(
            classify_gesture(make_pose(), make_face(), shaka_hands, None),
            "rockstar",
        )

    def test_classify_result_accepts_holistic_flat_landmark_lists(self):
        result = SimpleNamespace(
            pose_landmarks=make_pose(),
            face_landmarks=make_face(),
            left_hand_landmarks=make_hand(0.8, 0.7, "fist"),
            right_hand_landmarks=[],
            face_blendshapes=[Category("jawOpen", 0.8)],
        )

        self.assertEqual(classify_result(result), "laugh_and_point")


if __name__ == "__main__":
    unittest.main()
