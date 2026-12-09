
import cv2

img = cv2.imread("bat.jpg", cv2.IMREAD_GRAYSCALE)

ret, th_binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
ret, th_binary_inv = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY_INV)
ret, th_trunc = cv2.threshold(img, 127, 255, cv2.THRESH_TRUNC)
ret, th_tozero = cv2.threshold(img, 127, 255, cv2.THRESH_TOZERO)
ret, th_tozero_inv = cv2.threshold(img, 127, 255, cv2.THRESH_TOZERO_INV)

cv2.imshow("original", img)
cv2.imshow("Binary", th_binary)
cv2.imshow("Binary_Inverse", th_binary_inv)
cv2.imshow("Truncate", th_trunc)
cv2.imshow("To_Zero", th_tozero)
cv2.imshow("To_Zero_Inverse", th_tozero_inv)

cv2.waitKey(100000)
cv2.destroyAllWindows()
