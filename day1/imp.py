import cv2
import imutils
import numpy as py
img=cv2.imread('download.jpg')
cv2.imshow('Image 1',img)
cv2.imwrite('photo.jpeg',img)

resize=imutils.resize(img,width=500,height=500)
cv2.imshow('img2.jpg',img)
cv2.imshow('img33.jpg',resize)

cv2.waitKey(0)
cv2.destroyAllWindows()