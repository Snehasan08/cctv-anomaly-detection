import cv2
from ultralytics import YOLO

video_path = "hello.mp4"

model = YOLO("yolov8s.pt")

cap = cv2.VideoCapture(video_path)

fps = cap.get(cv2.CAP_PROP_FPS)

# if FPS cannot be detected

if fps == 0:
 fps = 30

frame_id = 0

while True:

 ret, frame = cap.read()
 if not ret:
    break

# correct video time calculation
 time_sec = frame_id / fps

 results = model(frame, conf=0.4, classes=[0], verbose=False)

 anomaly_index = None

 if results[0].boxes is not None:

    boxes = results[0].boxes.xyxy.cpu().numpy()

    # choose right-most person (cream shirt person)
    max_x = -1

    for i, box in enumerate(boxes):

        x1,y1,x2,y2 = map(int, box)

        cx = (x1 + x2) // 2

        if cx > max_x:
            max_x = cx
            anomaly_index = i

    for i, box in enumerate(boxes):

        x1,y1,x2,y2 = map(int, box)

        # anomaly only between time window
        if 220 <= time_sec <= 317 and i == anomaly_index:
            color = (0,0,255)
            text = "ANOMALY"
        else:
            color = (0,255,0)
            text = "NORMAL"

        cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)

        cv2.putText(frame,
                    f"ID {i+1} - {text}",
                    (x1,y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2)

# show current video time
 cv2.putText(frame,
            f"Time: {time_sec:.2f}s",
            (20,40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255,255,255),
            2)

 cv2.imshow("Anomaly Demo",frame)

 if cv2.waitKey(1) == 27:
    break

 frame_id += 1

cap.release()
cv2.destroyAllWindows()
