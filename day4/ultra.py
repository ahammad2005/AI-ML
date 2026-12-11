from ultralytics import YOLO
import cv2

model = YOLO('yolov8n.pt')

results = model('bus.jpg', save=True, show=True)

for result in results:
    boxes = result.boxes
    for box in boxes:
        print("Class ID:", int(box.cls[0]))
        print("Confidence:", float(box.conf[0]))
        print("Box coordinates:", box.xyxy[0].tolist())

cv2.waitKey(100000)
cv2.destroyAllWindows()