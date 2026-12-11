
import numpy as np
import imutils
import cv2
import time

# Model files
prototxt = "MobileNetSSD_deploy.prototxt"
model = "MobileNetSSD_deploy.caffemodel"

# Confidence threshold
confThresh = 0.2

# Object classes
CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat",
    "bottle", "bus", "car", "cat", "chair", "cow", "diningtable",
    "dog", "horse", "motorbike", "person", "pottedplant",
    "sheep", "sofa", "train","tvmonitor", "mobile"
]

# Generate random colors
COLORS = np.random.uniform(
    0, 255, size=(len(CLASSES), 3)
)

# Load the model
print("Loading model...")

net = cv2.dnn.readNetFromCaffe(
    prototxt, model
)

print("Model Loaded")
print("Starting Camera Feed...")

# Open webcam
vs = cv2.VideoCapture(0)

time.sleep(2.0)

if not vs.isOpened():
    print("Error: Camera not opening!")
    exit()

while True:

    # Read frame
    ret, frame = vs.read()

    if not ret:
        print("Cannot capture frame!")
        break

    # Resize frame
    frame = imutils.resize(frame, width=400)

    (h, w) = frame.shape[:2]

    # Create blob from image
    blob = cv2.dnn.blobFromImage(
        cv2.resize(frame, (300, 300)),
        0.007843,
        (300, 300),
        127.5
    )

    # Pass blob through network
    net.setInput(blob)

    detections = net.forward()

    # Process detections
    for i in range(detections.shape[2]):

        confidence = detections[0, 0, i, 2]

        # Filter weak detections
        if confidence > confThresh:

            idx = int(detections[0, 0, i, 1])

            # Get bounding box coordinates
            box = detections[0, 0, i, 3:7] * np.array(
                [w, h, w, h]
            )

            (startX, startY, endX, endY) = box.astype("int")

            # Get class name
            label = CLASSES[idx]

            # Get color
            color = COLORS[idx]

            # Draw rectangle
            cv2.rectangle(
                frame,
                (startX, startY),
                (endX, endY),
                color,
                2
            )

            # Display label and confidence
            text = "{}: {:.2f}%".format(
                label, confidence * 100
            )

            cv2.putText(
                frame,
                text,
                (startX, startY - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2
            )

    # Display output
    cv2.imshow("Object Detection", frame)

    # Press ESC to exit
    key = cv2.waitKey(1) & 0xFF

    if key == 27:
        break

# Release resources
vs.release()
cv2.destroyAllWindows()

print("Camera Closed")
