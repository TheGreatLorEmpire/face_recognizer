
import cv2
from pathlib import Path

class Caputre:
    def __init__(self, image_dir: Path = Path("./images"), cascade_path: Path = Path("./haarcascade_frontalface_default.xml"), camera_index: int = 0):
        self.image_dir = image_dir
        self.cap = cv2.VideoCapture(camera_index)
        self.cascade = cv2.CascadeClassifier(str(cascade_path))
        self.face_size = (200, 200)
        self.count = 0

    def process_image(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)

        for (x, y, w, h) in faces:
            return cv2.resize(gray[y: y+h, x: x+w], self.face_size)

        return None

    def run(self, username: str, window_title: str = "Capturing Images...", max_images: int = 300):
        user_dir = self.image_dir/username
        user_dir.mkdir(parents=True, exist_ok=True)

        while self.count <= max_images:
            status, frame = self.cap.read()

            if not status:
                continue

            image = self.process_image(frame)
            if image is not None:
                cv2.imshow(window_title, image)
                cv2.imwrite(str(user_dir/f"{self.count}-{username}.jpg"), image)
                self.count += 1

            if cv2.waitKey(1) == 13:
                break

        self.cap.release()
        cv2.destroyAllWindows()

        print(f"{self.count} images captured for {username}")
