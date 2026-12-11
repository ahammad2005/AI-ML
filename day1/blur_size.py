import cv2

img=cv2.imread("download.jpg")
img=cv2.resize(img,(600,400))

gImg=cv2.GaussianBlur(img,(41,41),0)
img2=cv2.GaussianBlur(img,(21,21),0)
img3=cv2.GaussianBlur(img,(5,5),0)

cv2.namedWindow('original',cv2.WINDOW_NORMAL)
cv2.namedWindow('gImg',cv2.WINDOW_NORMAL)
cv2.namedWindow('img2',cv2.WINDOW_NORMAL)
cv2.namedWindow('img3',cv2.WINDOW_NORMAL)

cv2.resizeWindow('original',600,400)
cv2.resizeWindow('gImg',600,400)
cv2.resizeWindow('img2',600,400)
cv2.resizeWindow('img3',600,400)

cv2.imshow("original",img)
cv2.imshow("gImg",gImg)
cv2.imshow("img2",img2)
cv2.imshow("img3",img3)

cv2.waitKey(10000)
cv2.destroyAllWindows()