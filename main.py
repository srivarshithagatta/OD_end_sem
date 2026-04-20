
import matplotlib
matplotlib.use('TkAgg')
import cv2
import matplotlib.pyplot as plt
from skimage.feature import hog
img = cv2.imread('image.jpg')
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
denoised = cv2.GaussianBlur(gray, (5,5), 0)
_, segmented = cv2.threshold(
    denoised, 0, 255,
    cv2.THRESH_BINARY + cv2.THRESH_OTSU
)
features, hog_img = hog(gray, visualize=True)

contours, _ = cv2.findContours(
    segmented,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

roi_img = img_rgb.copy()

for c in contours:
    x, y, w, h = cv2.boundingRect(c)
    cv2.rectangle(roi_img, (x,y), (x+w,y+h), (0,255,0), 2)

plt.figure(figsize=(10,8))

plt.subplot(2,2,1)
plt.imshow(gray, cmap='gray')
plt.title("Grayscale")
plt.axis('off')

plt.subplot(2,2,2)
plt.imshow(denoised, cmap='gray')
plt.title("Denoised")
plt.axis('off')

plt.subplot(2,2,3)
plt.imshow(segmented, cmap='gray')
plt.title("Segmented")
plt.axis('off')

plt.subplot(2,2,4)
plt.imshow(roi_img)
plt.title("ROI")
plt.axis('off')

plt.tight_layout()
plt.show()