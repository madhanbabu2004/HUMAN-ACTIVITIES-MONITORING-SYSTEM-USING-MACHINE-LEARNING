import cv2
from ultralytics import YOLO

def generate_preview_frame(video_path, output_image):
    model = YOLO("yolov8n.pt")
    cap = cv2.VideoCapture(video_path)

    ret, frame = cap.read()
    cap.release()

    if not ret:
        return False

    results = model(frame, verbose=False)[0]

    person_id = 0
    for box in results.boxes:
        if int(box.cls[0]) == 0:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"ID {person_id}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )
            person_id += 1

    cv2.imwrite(output_image, frame)
    return True
