import cv2
import numpy as np

# ---------------parameters from camera--------

fx = 3979.911
fy = 3979.911
cx = 1244.772
cy = 1019.507
doffs = 124.343
baseline = 193.001 / 1000   #distance between to camera changed to meters "  assumed it was mm"
width = 2964
height = 2000

num_disparities = 272 #to be div by 16

#--------------reading the pics grayscale------

left_photo = cv2.imread("im0.png",cv2.IMREAD_GRAYSCALE)
right_photo = cv2.imread("im1.png",cv2.IMREAD_GRAYSCALE)


#--------stereo block mathcing to find the diff in pixels between the two pics
stereo = cv2.StereoBM_create(numDisparities= num_disparities, blockSize=15) 
disparity = stereo.compute(left_photo, right_photo)



normalized_disparity = cv2.normalize(
disparity,
None,
0,
255,
cv2.NORM_MINMAX
)
normalized_disparity = normalized_disparity.astype(np.uint8)
heatmap_image = cv2.applyColorMap(normalized_disparity, cv2.COLORMAP_JET)
cv2.imwrite("normalized_heatmap.png", heatmap_image)
cv2.imshow("h",heatmap_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

x = 200
y = 300
d = disparity[y, x]
if d > 0 :
    depth = depth = (fx * baseline) / (d + doffs)
    print("Pixel:", (x, y))
    print("Disparity:", d)
    print("Depth:", depth, "meters")
else:
    print("this pixel has invalid disparity ")



