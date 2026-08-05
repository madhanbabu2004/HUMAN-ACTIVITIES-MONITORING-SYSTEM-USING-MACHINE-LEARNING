import cv2
import subprocess
from ultralytics import YOLO

yolo = YOLO("yolov8n.pt")

gender_net = cv2.dnn.readNetFromCaffe(
    "models/gender_deploy.prototxt",
    "models/gender_net.caffemodel"
)

GENDER_LIST = ["Male", "Female"]

def run_gender_analysis(input_path, output_path):
    temp_output = "static/temp_gender.avi"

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

    frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        if frame_count % 2 != 0:
            out.write(frame)
            continue


        results = yolo(frame, verbose=False)[0]

        for box in results.boxes:
            if int(box.cls[0]) == 0:  
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                person_roi = frame[y1:y2, x1:x2]
                if person_roi.size == 0:
                    continue

                blob = cv2.dnn.blobFromImage(
                    person_roi, 1.0, (227, 227),
                    (78.426, 87.768, 114.896), swapRB=False
                )

                gender_net.setInput(blob)
                gender_preds = gender_net.forward()
                gender = GENDER_LIST[gender_preds[0].argmax()]

                color = (255, 0, 255) if gender == "Female" else (0, 255, 0)

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, gender, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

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
