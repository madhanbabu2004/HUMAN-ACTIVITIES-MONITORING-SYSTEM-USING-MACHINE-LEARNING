import cv2
from ultralytics import YOLO

def analyze_video_description(video_path):
    model = YOLO("yolov8n.pt")
    cap = cv2.VideoCapture(video_path)

    standing = 0
    moving = 0
    running = 0
    total_people = 0

    prev_centers = {}
    frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        if frame_count % 10 != 0: 
            continue

        results = model(frame, verbose=False)[0]

        for i, box in enumerate(results.boxes):
            if int(box.cls[0]) == 0:
                total_people += 1
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                if i in prev_centers:
                    dx = abs(cx - prev_centers[i][0])
                    dy = abs(cy - prev_centers[i][1])

                    if dx < 5 and dy < 5:
                        standing += 1
                    elif dx < 20 and dy < 20:
                        moving += 1
                    else:
                        running += 1

                prev_centers[i] = (cx, cy)

    cap.release()

    description = "Video Analysis Summary:\n\n"

    if total_people == 0:
        description += "No people detected in the video."
        return description

    description += f"Total people detected: {total_people}\n"
    description += f"Standing behavior observed: {standing} instances\n"
    description += f"Moving behavior observed: {moving} instances\n"
    description += f"Running behavior observed: {running} instances\n\n"

    if running > moving and running > standing:
        description += "The video shows active movement with people running."
    elif standing > moving:
        description += "Most people in the video appear to be standing."
    else:
        description += "People in the video show normal movement patterns."

    return description
