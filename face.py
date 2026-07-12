"""
Face Recognition Real-time Webcam (InsightFace - no dlib required)
Install: py -3.11 -m pip install insightface onnxruntime opencv-python "numpy<2.0"
Run: py -3.11 face_recognition_app.py
- R = Register face
- D = Delete all
- Q = Quit
"""

import cv2
import numpy as np
import os
import pickle
import time
import threading
import insightface
from insightface.app import FaceAnalysis

FACE_DATA_FILE = "known_faces.pkl"

def load_known_faces():
    if os.path.exists(FACE_DATA_FILE):
        with open(FACE_DATA_FILE, "rb") as f:
            data = pickle.load(f)
            return data["embeddings"], data["names"]
    return [], []

def save_known_faces(embeddings, names):
    with open(FACE_DATA_FILE, "wb") as f:
        pickle.dump({"embeddings": embeddings, "names": names}, f)

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def draw_ui(frame, num_known, fps, face_data):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 36), (20, 20, 20), cv2.FILLED)
    cv2.putText(frame, f"Face Recognition | FPS: {fps:.1f} | DB: {num_known} faces",
                (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.rectangle(frame, (0, h - 30), (w, h), (20, 20, 20), cv2.FILLED)
    cv2.putText(frame, "[R] Register  [D] Delete All  [Q] Quit",
                (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1, cv2.LINE_AA)
    for (x1, y1, x2, y2), name, conf in face_data:
        color = (0, 220, 0) if name != "Unknown" else (0, 0, 220)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{name} {conf:.0f}%" if conf and name != "Unknown" else name
        lw = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0][0]
        cv2.rectangle(frame, (x1, y2), (x1 + lw + 8, y2 + 24), color, cv2.FILLED)
        cv2.putText(frame, label, (x1 + 4, y2 + 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

def register_face(frame, app, known_embeddings, known_names):
    faces = app.get(frame)
    if len(faces) == 0:
        print("[!] No face detected")
        return known_embeddings, known_names
    if len(faces) > 1:
        print("[!] Multiple faces - show only one")
        return known_embeddings, known_names
    name = input("Enter name: ").strip()
    if not name:
        return known_embeddings, known_names
    embedding = faces[0].embedding / np.linalg.norm(faces[0].embedding)
    known_embeddings.append(embedding)
    known_names.append(name)
    save_known_faces(known_embeddings, known_names)
    print(f"[OK] Registered '{name}' (total: {len(known_names)})")
    return known_embeddings, known_names


class AIThread(threading.Thread):
    def __init__(self, app):
        super().__init__(daemon=True)
        self.app = app
        self.lock = threading.Lock()
        self.input_frame = None
        self.face_data = []
        self.known_embeddings = []
        self.known_names = []
        self.running = True
        self.event = threading.Event()

    def submit(self, frame):
        with self.lock:
            self.input_frame = frame.copy()
        self.event.set()

    def get_results(self):
        with self.lock:
            return list(self.face_data)

    def set_known(self, embeddings, names):
        with self.lock:
            self.known_embeddings = list(embeddings)
            self.known_names = list(names)

    def run(self):
        while self.running:
            if not self.event.wait(timeout=1.0):
                continue
            self.event.clear()

            with self.lock:
                if self.input_frame is None:
                    continue
                frame = self.input_frame.copy()
                self.input_frame = None
                emb_list = list(self.known_embeddings)
                name_list = list(self.known_names)

            try:
                faces = self.app.get(frame)
                results = []
                for face in faces:
                    bbox = face.bbox.astype(int)
                    x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]
                    name, conf = "Unknown", None

                    if emb_list:
                        emb = face.embedding / np.linalg.norm(face.embedding)
                        sims = [cosine_similarity(emb, e) for e in emb_list]
                        idx = int(np.argmax(sims))
                        if sims[idx] > 0.4:
                            name = name_list[idx]
                            conf = sims[idx] * 100

                    results.append(((x1, y1, x2, y2), name, conf))

                with self.lock:
                    self.face_data = results
            except Exception as e:
                print(f"[AI Error] {e}")

    def stop(self):
        self.running = False
        self.event.set()


def main():
    print("Face Recognition - Real-time (InsightFace)")
    print("Loading AI model (first run may take a moment)...")

    app = FaceAnalysis(name="buffalo_sc", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(320, 320))
    print("Model loaded!")

    known_embeddings, known_names = load_known_faces()
    print(f"Loaded {len(known_names)} faces")
    print("R=Register  D=Delete  Q=Quit")

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("Cannot open camera")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    ai = AIThread(app)
    ai.set_known(known_embeddings, known_names)
    ai.start()

    fps = 0.0
    frame_count = 0
    fps_timer = time.time()
    send_n = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        send_n += 1
        if send_n >= 3:
            ai.submit(frame)
            send_n = 0

        face_data = ai.get_results()

        frame_count += 1
        now = time.time()
        if now - fps_timer >= 1.0:
            fps = frame_count / (now - fps_timer)
            frame_count = 0
            fps_timer = now

        draw_ui(frame, len(known_names), fps, face_data)
        cv2.imshow("Face Recognition", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q')):
            break
        elif key in (ord('r'), ord('R')):
            print("\n[Register]")
            known_embeddings, known_names = register_face(frame, app, known_embeddings, known_names)
            ai.set_known(known_embeddings, known_names)
        elif key in (ord('d'), ord('D')):
            c = input("Delete all? (y/n): ").strip().lower()
            if c == 'y':
                known_embeddings, known_names = [], []
                ai.set_known([], [])
                if os.path.exists(FACE_DATA_FILE):
                    os.remove(FACE_DATA_FILE)
                print("Deleted all")

    ai.stop()
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()