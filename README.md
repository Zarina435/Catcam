# CatCam

CatCam is a Windows desktop app that shows a live webcam feed next to a cat meme selected from the user's gesture. It uses Tkinter for the window, OpenCV for webcam frames, Pillow for image display, and MediaPipe for on-device landmark detection.

## Run

Double-click `start.bat`. On first launch, it sets up a Python 3.14 environment, installs the dependencies in `requirements.txt`, and downloads the MediaPipe model. An internet connection is needed for this first-time setup. After that, `start.bat` starts the app.

A connected camera is required. Close the window to stop the camera and detector.

## Which model does CatCam use?

CatCam uses Google's **MediaPipe Holistic Landmarker** task:

- Model file: `holistic_landmarker.task`
- Python API: `mediapipe.tasks.python.vision.HolisticLandmarker`
- Running mode: `VIDEO`
- Optional face output: face blendshapes, including `jawOpen`

Holistic combines face, pose, and left/right hand landmark detection. CatCam sends each webcam frame to this model locally and uses its landmarks as input to the gesture rules. It does **not** use a separate trained model to classify the meme, generate cat images, or compare the user's full image to a meme.

References:

- [MediaPipe Holistic Landmarker documentation](https://developers.google.com/edge/mediapipe/solutions/vision/holistic_landmarker/python)
- [Holistic Landmarker model file](https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/1/holistic_landmarker.task)
- [MediaPipe setup for Python](https://developers.google.com/edge/mediapipe/solutions/setup_python)

## How it works

1. `start.bat` checks the Python environment and model file, then starts `app.pyw`.
2. `app.pyw` opens the webcam and displays each new frame on the left side of the window.
3. A background worker runs Holistic inference so model loading and gesture detection do not block the camera preview. A one-frame queue drops stale frames when inference is slower than the camera.
4. `gesture_classifier.py` applies hand-written geometric rules to the returned face, hand, pose, and blendshape landmarks.
5. The selected image from `images/` appears on the right. A candidate gesture must persist for 0.25 seconds before the displayed meme changes.

The meme is an existing local image; CatCam does not animate a drawn cat to match the body pose.

## Gesture-to-image mapping

The rules are checked in order. If no rule matches, CatCam shows `pokercat.jpg`.

| Gesture | Current detection rule | Image |
| --- | --- | --- |
| Side eye, left or right | Nose is horizontally displaced from the eye midpoint | `left-side-eye.jpg` or `right-side-eye.jpg` |
| Judgy cat | No hand is detected and the pose landmarks indicate a lowered head | `judgy.jpg` |
| Laugh and point | The `jawOpen` blendshape is above a threshold and at least one hand is detected | `laugh-and-point.gif` |
| Muehehe | Both index fingers are extended, with their tips touching near the mouth; the other fingers may be open or curled | `muehehe.jpg` |
| Devastated cat | Two hands are detected on opposite sides of the face at ear height | `devastated.jpg` |
| Crash out cat | Two hands with at least two curled fingers each are beside the mouth | `crash-out.png` |
| Dance | Two open palms have different vertical positions | `dance.gif` |
| Punch | Exactly one detected hand is classified as a fist | `punch.jpg` |
| Rockstar | Thumb and pinky are extended while other fingers are curled | `rockstar.jpg` |
| Shhh | An extended index fingertip touches the mouth area, regardless of finger direction | `shhh.jpg` |
| One finger up | An index finger is raised away from the face | `actually.jpg` |
| Kidnap cat | An open palm is close to the face | `kidnap.png` |
| No monies | A single open palm is away from the face or closer to the camera than the nose | `no-money.jpg` |
| No matching gesture | Default result | `pokercat.jpg` |

## Why gesture detection can be imperfect

Gesture selection is based on fixed landmark-distance, finger-joint angle, and position thresholds, not a gesture-trained classifier. Specific hand shapes such as two touching index fingers and two fists near the face are checked before more general face or hand rules. Detection can still vary with camera angle, lighting, distance, occlusion, hand orientation, and how clearly a landmark is visible. For example, side-eye is approximated from nose displacement, and a lowered head is inferred from pose landmarks.

The webcam is requested at 640 × 480. Keep your face and hands visible and well lit, and hold a gesture briefly. If a gesture is misclassified, its threshold or rule order in `gesture_classifier.py` may need tuning for the camera and gesture.

The window title shows the gesture currently detected and the meme being displayed. Use it to tell whether a gesture was not recognized or was recognized but did not change the image.

## Privacy

Frames are processed on the local computer. CatCam does not record or upload webcam video. The model and Python packages are downloaded during setup; normal app use does not require the video to be sent to a server.
