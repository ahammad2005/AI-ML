import cv2
import numpy as np
import os
import csv
from datetime import datetime
haar_file = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
face_cascade = cv2.CascadeClassifier(haar_file)
if face_cascade.empty():
    print("Error: Haar Cascade file not loaded!")
    exit()
datasets = 'datasets'
if not os.path.isdir(datasets):
    print("Error: Dataset folder not found!")
    exit()
images = []
labels = []
names = {}
id = 0
width, height = 130, 100
for subdir in sorted(os.listdir(datasets)):
    subjectpath = os.path.join(datasets, subdir)
    if not os.path.isdir(subjectpath):
        continue
    names[id] = subdir
    for filename in os.listdir(subjectpath):
        path = os.path.join(subjectpath, filename)
        try:
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                print(f"Skipping invalid image: {path}")
                continue
            img = cv2.resize(img, (width, height))
            images.append(img)
            labels.append(id)
        except Exception as e:
            print(f"Error loading image {path}: {e}")
    id += 1
if len(images) == 0:
    print("Error: No face images found in dataset!")
    exit()
images = np.array(images, dtype=np.uint8)
labels = np.array(labels, dtype=np.int32)
print("Total images:", len(images))
print("Total persons:", len(names))
print("Names:", names)
if not hasattr(cv2, 'face'):
    print("Error: Install opencv-contrib-python!")
    exit()
model = cv2.face.LBPHFaceRecognizer_create()
model.train(images, labels)
print("Face Recognition Model Trained Successfully!")
def markAttendance(name):
    file = 'attendance.csv'
    today = datetime.now().strftime('%Y-%m-%d')
    if not os.path.isfile(file):
        with open(file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Name', 'DateTime'])
    with open(file, 'r', newline='') as f:

        reader = csv.reader(f)
        next(reader, None)

        for row in reader:

            if len(row) >= 2:

                if row[0] == name and row[1].startswith(today):
                    return

    now = datetime.now()
    dtString = now.strftime('%Y-%m-%d %H:%M:%S')

    with open(file, 'a', newline='') as f:

        writer = csv.writer(f)
        writer.writerow([name, dtString])

    print(f"Attendance marked for {name}")


webcam = cv2.VideoCapture(0)

if not webcam.isOpened():
    print("Error: Cannot open webcam!")
    exit()

cnt = 0

while True:

    ret, im = webcam.read()

    if not ret:
        print("Error capturing image from webcam")
        break

    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5
    )

    if len(faces) == 0:
        cnt = 0

    for (x, y, w, h) in faces:

        face = gray[y:y+h, x:x+w]

        face_resize = cv2.resize(face, (width, height))

        prediction = model.predict(face_resize)

        label = prediction[0]
        confidence = prediction[1]

        cv2.rectangle(
            im,
            (x, y),
            (x+w, y+h),
            (0, 255, 0),
            2
        )

        if confidence < 80:

            name = names[label]

            cv2.putText(
                im,
                f'{name} - {confidence:.0f}',
                (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            print("Recognized:", name)

            markAttendance(name)

            cnt = 0

        else:

            cv2.putText(
                im,
                'Unknown',
                (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

            cnt += 1

            if cnt > 100:

                print("Unknown Person Detected!")

                cv2.imwrite("unknown.jpg", im)

                cnt = 0

    cv2.imshow('Face Recognition Attendance System', im)

    key = cv2.waitKey(10)

    if key == 27:
        break

webcam.release()
cv2.destroyAllWindows()

print("Face Recognition System Stopped!")