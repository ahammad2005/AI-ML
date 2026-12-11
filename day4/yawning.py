import cv2
import winsound

# Load Haar Cascade files
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_eye.xml'
)

mouth_cascade = cv2.CascadeClassifier('haarcascade_mcs_mouth.xml')

# Counters
EYE_CLOSED_FRAMES = 20
YAWN_FRAMES = 2

eye_closed_counter = 0
yawn_counter = 0
yawn_alerted = False

# Open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    if len(faces) == 0:
        eye_closed_counter = 0
        yawn_counter = 0
        yawn_alerted = False

    for (x, y, w, h) in faces:

        cv2.rectangle(frame, (x,y), (x+w,y+h), (255,0,0), 2)

        roi_gray = gray[y:y+h, x:x+w]
        roi_color = frame[y:y+h, x:x+w]

        # Eye detection
        eyes = eye_cascade.detectMultiScale(roi_gray)

        if len(eyes) == 0:
            eye_closed_counter += 1

            if eye_closed_counter >= EYE_CLOSED_FRAMES:
                cv2.putText(frame, "DROWSINESS ALERT!",
                            (50,50), cv2.FONT_HERSHEY_SIMPLEX,
                            1, (0,0,255), 2)
                winsound.Beep(1000, 500)
        else:
            eye_closed_counter = 0

            for (ex,ey,ew,eh) in eyes:
                cv2.rectangle(roi_color, (ex,ey),
                              (ex+ew,ey+eh), (0,255,0), 2)

        # Detect mouth only in lower face region
        lower_y = int(h * 0.45)
        lower_face = roi_gray[lower_y:h, :]

        mouths = mouth_cascade.detectMultiScale(
            lower_face,
            scaleFactor=1.1,
            minNeighbors=15,
            minSize=(40,25)
        )

        yawn_detected = False

        for (mx,my,mw,mh) in mouths:

            # Calculate mouth measurements
            mouth_ratio = mh / mw
            height_ratio = mh / h
            width_ratio = mw / w

            # Filter smiling and small mouth detections
            if (mouth_ratio >= 0.35 and
                height_ratio >= 0.12 and
                width_ratio >= 0.25):

                yawn_detected = True

                cv2.rectangle(
                    roi_color,
                    (mx, my + lower_y),
                    (mx+mw, my+mh + lower_y),
                    (0,0,255), 2
                )

        # Yawning counter
        if yawn_detected:
            yawn_counter += 1
        else:
            yawn_counter = 0
            yawn_alerted = False

        # Yawning alert
        if yawn_counter >= YAWN_FRAMES and not yawn_alerted:

            cv2.putText(frame, "YAWNING ALERT!",
                        (50,100), cv2.FONT_HERSHEY_SIMPLEX,
                        1, (0,0,255), 2)

            winsound.Beep(1500, 500)
            yawn_alerted = True

    cv2.imshow('Drowsiness and Yawning Detection', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()