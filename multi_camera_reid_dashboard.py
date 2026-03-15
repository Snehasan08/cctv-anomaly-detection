import cv2
from ultralytics import YOLO
from person_reid_system import GlobalPersonTracker

# change these to your videos

video1 = "hey.mp4"
video2 = "hi.mp4"

# Load YOLO

print("Loading YOLO...")
model = YOLO("yolov8s.pt")

# Shared ReID tracker (IMPORTANT)

reid_tracker = GlobalPersonTracker()

cap1 = cv2.VideoCapture(video1)
cap2 = cv2.VideoCapture(video2)

camera1_id = "cam1"
camera2_id = "cam2"

while True:
 ret1, frame1 = cap1.read()
 ret2, frame2 = cap2.read()

 if not ret1 or not ret2:
  break

 timestamp = cv2.getTickCount() / cv2.getTickFrequency()

# Run YOLO tracking
 results1 = model.track(
    frame1,
    persist=True,
    tracker="botsort.yaml",
    classes=[0],
    conf=0.4,
    verbose=False
)

 results2 = model.track(
    frame2,
    persist=True,
    tracker="botsort.yaml",
    classes=[0],
    conf=0.4,
    verbose=False
)

# -------- Camera 1 --------
 if results1[0].boxes is not None and results1[0].boxes.id is not None:

    boxes = results1[0].boxes.xyxy.cpu().numpy()
    ids = results1[0].boxes.id.cpu().numpy().astype(int)

    for box, track_id in zip(boxes, ids):

        global_id = reid_tracker.update_global_tracking(
            camera1_id,
            track_id,
            frame1,
            box.tolist(),
            1.0,
            timestamp
        )

        x1, y1, x2, y2 = map(int, box)

        cv2.rectangle(frame1,(x1,y1),(x2,y2),(0,255,0),2)
        cv2.putText(frame1,
                    f"cam1-ID:{global_id}",
                    (x1,y1-5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0,255,0),
                    2)

# -------- Camera 2 --------
 if results2[0].boxes is not None and results2[0].boxes.id is not None:

    boxes = results2[0].boxes.xyxy.cpu().numpy()
    ids = results2[0].boxes.id.cpu().numpy().astype(int)

    for box, track_id in zip(boxes, ids):

        global_id = reid_tracker.update_global_tracking(
            camera2_id,
            track_id,
            frame2,
            box.tolist(),
            1.0,
            timestamp
        )

        x1, y1, x2, y2 = map(int, box)

        cv2.rectangle(frame2,(x1,y1),(x2,y2),(0,255,0),2)
        cv2.putText(frame2,
                    f"cam2-ID:{global_id}",
                    (x1,y1-5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0,255,0),
                    2)

# Resize frames to same size
 frame1 = cv2.resize(frame1,(640,480))
 frame2 = cv2.resize(frame2,(640,480))

# Combine side-by-side
 combined = cv2.hconcat([frame1,frame2])

 cv2.imshow("Multi Camera ReID System",combined)

 if cv2.waitKey(1) & 0xFF == ord('q'):
    break

cap1.release()
cap2.release()
cv2.destroyAllWindows()
