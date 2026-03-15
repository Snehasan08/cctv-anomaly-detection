import cv2

video = "hello.mp4"

cap = cv2.VideoCapture(video)

def mouse_click(event, x, y, flags, param):
 if event == cv2.EVENT_LBUTTONDOWN:
  print("Clicked position:", x, y)

cv2.namedWindow("Video")
cv2.setMouseCallback("Video", mouse_click)

while True:

 ret, frame = cap.read()
 if not ret:
    break

 cv2.imshow("Video", frame)

 key = cv2.waitKey(30)

 if key == 27:
    break


cap.release()
cv2.destroyAllWindows()
