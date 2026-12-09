import cv2
alg="haarcascade_frontalface_default.xml"
hear_cascade=cv2.CascadeClassifier(alg)
cam=cv2.VideoCapture(0)

while True:
    _,img=cam.read()
    grayImage=cv2.cvtColor(img,cv2.COLOR_RGB2GRAY)
    face=hear_cascade.detectMultiScale(grayImage,1.3,4)
    for(x,y,w,h) in face:
        cv2.rectangle(img,(x,y),(x+w,y+h),(255,255,0),10)
    cv2.imshow("FaceDetection",img)
    key=cv2.waitKey(10)
    if key ==27:
        break
cam.release()
cv2.destroyAllWindows()