
import cv2
import numpy as np
from matplotlib import pyplot as plt

# 1. Gaussian Blur

img = cv2.imread("download.jpg")
img = cv2.resize(img,(600,400))

gImg = cv2.GaussianBlur(img,(41,41),0)
img2 = cv2.GaussianBlur(img,(21,21),0)
img3 = cv2.GaussianBlur(img,(5,5),0)

cv2.imshow("original",img)
cv2.imshow("gImg",gImg)
cv2.imshow("img2",img2)
cv2.imshow("img3",img3)


# 2. Thresholding

gray = cv2.imread("download.jpg",0)

_, th_binary = cv2.threshold(gray,127,255,cv2.THRESH_BINARY)
_, th_binary_inv = cv2.threshold(gray,127,255,cv2.THRESH_BINARY_INV)
_, th_trunc = cv2.threshold(gray,127,255,cv2.THRESH_TRUNC)
_, th_tozero = cv2.threshold(gray,127,255,cv2.THRESH_TOZERO)
_, th_tozero_inv = cv2.threshold(gray,127,255,cv2.THRESH_TOZERO_INV)

cv2.imshow("Binary",th_binary)
cv2.imshow("Binary_Inverse",th_binary_inv)
cv2.imshow("Truncate",th_trunc)
cv2.imshow("To_Zero",th_tozero)
cv2.imshow("To_Zero_Inverse",th_tozero_inv)


# 3. Otsu Thresholding

ret, thresh_img = cv2.threshold(gray,0,255,cv2.THRESH_BINARY + cv2.THRESH_OTSU)

print("Optimal value:",ret)

cv2.imshow("Otsu",thresh_img)


# 4. Canny Edge Detection

minthresh = 100
maxthresh = 200

edges = cv2.Canny(gray,minthresh,maxthresh)

plt.subplot(121)
plt.imshow(gray,cmap='binary')
plt.title('Original Image')
plt.xticks([])
plt.yticks([])

plt.subplot(122)
plt.imshow(edges,cmap='gray')
plt.title('Edge Image')
plt.xticks([])
plt.yticks([])

plt.show()


cv2.waitKey(10000)
cv2.destroyAllWindows()
