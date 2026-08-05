import cv2
import subprocess
from ultralytics import YOLO

def run_crime_detection(input_path, output_path):
    temp_output = "static/temp_crime.avi"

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

    prev_centers = {}
    suspicious_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, verbose=False)[0]

        for i, box in enumerate(results.boxes):
            if int(box.cls[0]) == 0:  # person
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                label = "Normal"
                color = (0, 255, 0)

                if i in prev_centers:
                    dx = abs(cx - prev_centers[i][0])
                    dy = abs(cy - prev_centers[i][1])

                    movement = dx + dy

                    # 🚨 Suspicious behavior rules
                    if movement > 25:
                        label = "Suspicious Activity"
                        color = (0, 0, 255)
                        suspicious_count += 1

                prev_centers[i] = (cx, cy)

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    frame,
                    label,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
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

    return suspicious_count