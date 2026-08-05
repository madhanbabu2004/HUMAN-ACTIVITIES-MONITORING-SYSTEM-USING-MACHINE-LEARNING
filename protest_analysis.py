import cv2
import subprocess
from ultralytics import YOLO

def run_protest_detection(input_path, output_path):
    temp_output = "static/temp_protest.avi"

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

    protest_object_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, verbose=False)[0]

        for box in results.boxes:
            cls = int(box.cls[0])
            label = model.names[cls]

            # Protest-related classes (heuristic)
            if label in ["person", "flag", "banner"]:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                protest_object_count += 1

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(
                    frame,
                    label.upper(),
                    (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2
                )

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

    return protest_object_count
