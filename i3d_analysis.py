import cv2

def run_i3d_stampede_detection(video_path):
    """
    Placeholder I3D-based stampede detection.
    This function will later be replaced with
    real I3D inference logic.
    """

    cap = cv2.VideoCapture(video_path)
    frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1

        if frame_count > 50:
            break

    cap.release()

    result = {
        "event": "No Stampede Detected",
        "confidence": 0.62,
        "description": "Crowd movement appears normal with no sudden surge."
    }

    return result
