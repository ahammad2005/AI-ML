import cv2
img=cv2.imread("bat.jpg",0)

ret,thresh_img=cv2.threshold(img,0,255,cv2.THRESH_BINARY +cv2.THRESH_OTSU)
print("optimal value:",ret)

cv2.imshow("original", img)
cv2.imshow("otus", thresh_img)

cv2.waitKey(10000)
cv2.destroyAllWindows()