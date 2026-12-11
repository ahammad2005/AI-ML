import cv2
import numpy as np
from matplotlib import pyplot as plt 
img =cv2.imread("download.jpg",0)
minthresh=100
maxthresh=200
edges=cv2.Canny(img,minthresh,maxthresh)
plt.subplot(121),plt.imshow(img,cmap='binary')
plt.title('Original Image'),plt.xticks([]),plt.yticks([])
plt.subplot(122),plt.imshow(edges,cmap='gray')
plt.title('Edge Image'),plt.xticks([]),plt.yticks([])
plt.show()