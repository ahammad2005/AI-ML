import cv2
img=cv2.imread("download.jpg")
gImg=cv2.GaussianBlur(img,(41,41),0)
img2=cv2.GaussianBlur(img,(21,21),0)
img3=cv2.GaussianBlur(img,(5,5),0)

cv2.imshow("orginal",img)

cv2.imshow("gImg",gImg)

cv2.imshow("img2",img2)
cv2.imshow("img3",img3)

cv2.waitKey(100000)
cv2.destroyAllWindows()