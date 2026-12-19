from queue import Empty, Full, Queue
from threading import Event, Thread
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox

try:
    import cv2
    import mediapipe as mp
    from PIL import Image, ImageOps, ImageSequence, ImageTk
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
except ImportError as error:
    root = tk.Tk()
    root.withdraw()
    messagebox.showerror(
        "Missing dependencies",
        "Run start.bat to install the required components.\n\n"
        f"Details: {error}",
    )
    root.destroy()
    raise

from gesture_classifier import MEME_FILES, classify_result


MODEL_PATH = Path(__file__).with_name("holistic_landmarker.task")
IMAGE_DIRECTORY = Path(__file__).with_name("images")
GESTURE_HOLD_SECONDS = 0.25


class CatCam:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("CatCam")
        self.root.geometry("1000x620")
        self.root.minsize(700, 420)
        self.root.configure(bg="#fff3e8")
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self.canvas = tk.Canvas(
            self.root,
            bg="#fff3e8",
            highlightthickness=0,
            borderwidth=0,
        )
        self.canvas.pack(fill="both", expand=True)

        self.camera = None
        self.frame_queue = Queue(maxsize=1)
        self.meme_queue = Queue(maxsize=1)
        self.worker_events = Queue()
        self.stop_event = Event()
        self.inference_thread = None
        self.camera_item = None
        self.meme_item = None
        self.camera_photo = None
        self.meme_photo = None
        self.meme_frames = {}
        self.current_meme = "poker"
        self.detected_meme = "poker"
        self.candidate_meme = None
        self.candidate_since = 0.0
        self.last_meme_render = None
        self.timestamp_ms = 0
        self.started_at = time.monotonic()
        self.root.after(150, self.start)

    def load_meme_images(self):
        loaded_files = {}
        for meme, filename in MEME_FILES.items():
            path = IMAGE_DIRECTORY / filename
            if not path.is_file():
                raise FileNotFoundError(f"Missing meme image: {path}")
            if filename not in loaded_files:
                frames = []
                with Image.open(path) as image:
                    for frame in ImageSequence.Iterator(image):
                        frames.append(
                            (
                                frame.convert("RGB").copy(),
                                max(int(frame.info.get("duration", 100)), 30),
                            )
                        )
                loaded_files[filename] = frames
            self.meme_frames[meme] = loaded_files[filename]

    def start(self):
        if not MODEL_PATH.is_file():
            messagebox.showerror(
                "Holistic model missing",
                "holistic_landmarker.task was not found. Run start.bat again to download it.",
                parent=self.root,
            )
            self.close()
            return

        try:
            self.load_meme_images()
        except (OSError, ValueError) as error:
            messagebox.showerror(
                "Meme image error",
                f"Could not load the images in the images folder:\n{error}",
                parent=self.root,
            )
            self.close()
            return

        self.camera = cv2.VideoCapture(0)
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not self.camera.isOpened():
            messagebox.showerror(
                "Camera not found",
                "Connect a camera and reopen CatCam.",
                parent=self.root,
            )
            self.close()
            return

        self.root.title("CatCam - Loading gesture model...")
        self.root.update_idletasks()
        success, preview_frame = self.camera.read()
        if not success:
            messagebox.showerror(
                "Camera returned no image",
                "The camera opened but did not provide a video frame.",
                parent=self.root,
            )
            self.close()
            return
        preview_frame = cv2.flip(preview_frame, 1)
        preview_frame = cv2.cvtColor(preview_frame, cv2.COLOR_BGR2RGB)
        self.draw_view(preview_frame, self.current_meme)
        self.root.update_idletasks()

        self.inference_thread = Thread(
            target=self.inference_loop,
            name="CatCamInference",
            daemon=True,
        )
        self.inference_thread.start()
        self.update_frame()

    def update_frame(self):
        if self.camera is None:
            return

        if not self.process_worker_events():
            return

        success, frame = self.camera.read()
        if not success:
            messagebox.showerror(
                "Camera disconnected",
                "Could not read video from the camera. Check the connection and try again.",
                parent=self.root,
            )
            self.close()
            return

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.timestamp_ms = max(self.timestamp_ms + 1, int(time.monotonic() * 1000))
        self.enqueue_latest(
            self.frame_queue,
            (self.timestamp_ms, rgb_frame.copy()),
        )
        self.process_meme_results()
        self.draw_view(rgb_frame, self.current_meme)
        self.root.after(10, self.update_frame)

    def inference_loop(self):
        try:
            options = vision.HolisticLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
                running_mode=vision.RunningMode.VIDEO,
                output_face_blendshapes=True,
            )
            landmarker = vision.HolisticLandmarker.create_from_options(options)
        except Exception as error:
            self.worker_events.put(
                ("error", "Could not load the gesture model", str(error))
            )
            return

        if self.stop_event.is_set():
            landmarker.close()
            return
        self.worker_events.put(("ready", "", ""))

        try:
            while not self.stop_event.is_set():
                try:
                    timestamp_ms, frame = self.frame_queue.get(timeout=0.1)
                except Empty:
                    continue

                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
                result = landmarker.detect_for_video(image, timestamp_ms)
                meme = classify_result(result)
                self.enqueue_latest(self.meme_queue, meme)
        except Exception as error:
            if not self.stop_event.is_set():
                self.worker_events.put(
                    ("error", "Gesture detection error", str(error))
                )
        finally:
            landmarker.close()

    @staticmethod
    def enqueue_latest(target_queue, item):
        try:
            target_queue.put_nowait(item)
        except Full:
            try:
                target_queue.get_nowait()
            except Empty:
                pass
            try:
                target_queue.put_nowait(item)
            except Full:
                pass

    def process_worker_events(self):
        while True:
            try:
                event, title, detail = self.worker_events.get_nowait()
            except Empty:
                return True

            if event == "ready":
                self.root.title("CatCam")
            else:
                messagebox.showerror(title, detail, parent=self.root)
                self.close()
                return False

    def process_meme_results(self):
        try:
            meme = self.meme_queue.get_nowait()
        except Empty:
            return
        self.detected_meme = meme
        self.update_meme_selection(meme)
        self.root.title(
            f"CatCam | detected: {self.detected_meme} | displayed: {self.current_meme}"
        )

    def update_meme_selection(self, meme):
        now = time.monotonic()
        if meme != self.candidate_meme:
            self.candidate_meme = meme
            self.candidate_since = now
        elif now - self.candidate_since >= GESTURE_HOLD_SECONDS:
            self.current_meme = meme

    def get_meme_frame(self, meme):
        frames = self.meme_frames[meme]
        total_duration = sum(duration for _, duration in frames)
        elapsed = int((time.monotonic() - self.started_at) * 1000) % total_duration
        for index, (_, duration) in enumerate(frames):
            if elapsed < duration:
                return index, frames[index][0]
            elapsed -= duration
        return 0, frames[0][0]

    def draw_view(self, frame, meme):
        width = max(self.canvas.winfo_width(), 2)
        height = max(self.canvas.winfo_height(), 2)
        camera_width = width // 2
        meme_width = width - camera_width

        if self.camera_item is None:
            self.camera_item = self.canvas.create_image(0, 0, anchor="nw")
            self.meme_item = self.canvas.create_image(camera_width, 0, anchor="nw")
        self.canvas.coords(self.camera_item, 0, 0)
        self.canvas.coords(self.meme_item, camera_width, 0)

        camera_image = ImageOps.fit(
            Image.fromarray(frame),
            (camera_width, height),
            method=Image.Resampling.BILINEAR,
        )
        self.camera_photo = ImageTk.PhotoImage(camera_image)
        self.canvas.itemconfigure(self.camera_item, image=self.camera_photo)

        frame_index, meme_frame = self.get_meme_frame(meme)
        render_state = (meme, frame_index, meme_width, height)
        if render_state != self.last_meme_render:
            contained = ImageOps.contain(
                meme_frame,
                (meme_width, height),
                method=Image.Resampling.LANCZOS,
            )
            meme_image = Image.new("RGB", (meme_width, height), "#fff3e8")
            meme_image.paste(
                contained,
                ((meme_width - contained.width) // 2, (height - contained.height) // 2),
            )
            self.meme_photo = ImageTk.PhotoImage(meme_image)
            self.canvas.itemconfigure(self.meme_item, image=self.meme_photo)
            self.last_meme_render = render_state

    def close(self):
        self.stop_event.set()
        if self.camera is not None:
            self.camera.release()
            self.camera = None
        if self.root.winfo_exists():
            self.root.destroy()


if __name__ == "__main__":
    CatCam().root.mainloop()
