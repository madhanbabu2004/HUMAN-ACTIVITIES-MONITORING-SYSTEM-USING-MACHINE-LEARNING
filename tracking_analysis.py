import cv2
import subprocess
from ultralytics import YOLO
import math

def run_tracking_analysis(input_path, output_path, target_id):
    temp_output = "static/temp_tracking.avi"

    model = YOLO("yolov8n.pt")
    cap = cv2.VideoCapture(input_path)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25

    out = cv2.VideoWriter(
        temp_output,
        cv2.VideoWriter_fourcc(*"XVID"),
        fps,
        (width, height)
    )

    next_id = 0
    tracks = {}

    locked = False
    locked_center = None

    def distance(p1, p2):
        return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, verbose=False)[0]
        detections = []

        for box in results.boxes:
            if int(box.cls[0]) == 0:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                detections.append((cx, cy, x1, y1, x2, y2))

        updated_tracks = {}

        for cx, cy, x1, y1, x2, y2 in detections:
            matched_id = None
            for track_id, (px, py) in tracks.items():
                if distance((cx, cy), (px, py)) < 50:
                    matched_id = track_id
                    break

            if matched_id is None:
                matched_id = next_id
                next_id += 1

            updated_tracks[matched_id] = (cx, cy)

            if matched_id == target_id and not locked:
                locked = True
                locked_center = (cx, cy)

        if locked and detections:
            closest = min(
                detections,
                key=lambda d: distance((d[0], d[1]), locked_center)
            )
            cx, cy, x1, y1, x2, y2 = closest
            locked_center = (cx, cy)

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.putText(
                frame,
                "TRACKING",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

        tracks = updated_tracks
        out.write(frame)

    cap.release()
    out.release()

    subprocess.run([
        r"C:\ffmpeg\bin\ffmpeg.exe", "-y",
        "-i", temp_output,
        "-vcodec", "libx264",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        output_path
    ])
