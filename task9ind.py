import cv2
import numpy as np

# ---------------parameters from camera--------
# i changed them into dict because i didnt initiate the code as a class so this is the easiset way to handle the two files now.

parameters1 = {
    "fx": 3979.911,
    "fy": 3979.911,
    "cx": 1244.772,
    "cy": 1019.507,
    "doffs": 124.343,
    "baseline": 193.001 / 1000,
    "width": 2964,
    "height": 2000,
    "num_disparities": 272
}

parameters2 = {
    "fx": 6338.47,
    "fy": 6338.47,

    "cx": 1035.675,
    "cy": 960.073,

    "doffs": 479.489,

    "baseline": 171.548 / 1000,

    "width": 2796,
    "height": 1984,

    "num_disparities": 400
}

def main_code(left_img, right_img , parameters):    
    fx = parameters["fx"]
    fy = parameters["fy"]
    baseline = parameters["baseline"]
    width = parameters["width"]
    height = parameters["height"]
    num_disparities = parameters["num_disparities"]
    cy = parameters["cy"]
    cx = parameters["cx"]
    doffs = parameters["doffs"]


    
    #--------------reading the pics grayscale------

    left_photo = cv2.imread(left_img,cv2.IMREAD_GRAYSCALE)
    right_photo = cv2.imread(right_img,cv2.IMREAD_GRAYSCALE)

    # -------- stereo block mathcing to find the diff in pixels between the two pics

    stereo = cv2.StereoBM_create(numDisparities= num_disparities, blockSize=15) 
    disparity = stereo.compute(left_photo, right_photo)
    
    #since disparity is an array now we will use normalize to get a normal pic 
    
    normalized_disparity = cv2.normalize(
        disparity,
        None,
        0,
        255,
        cv2.NORM_MINMAX
        )

    # changing the data type so we can use it in applycolormap

    normalized_disparity = normalized_disparity.astype(np.uint8)
    heatmap_image = cv2.applyColorMap(normalized_disparity, cv2.COLORMAP_JET)

    # saving and showing the heat mapped pic 
    cv2.imwrite("normalized_heatmap.png", heatmap_image) 
    cv2.imshow("h",heatmap_image)
    cv2.waitKey(0)                 #to keep showing the until pressing any key
    cv2.destroyAllWindows()
    x = 1000
    y = 800
    d = disparity[y, x] / 16.0
    if d > 0 :
        depth = (fx * baseline) / (d + doffs)
        print("Pixel:", (x, y))
        print("Disparity:", d)
        print("Depth:", depth, "meters")
    else:
        print("this pixel has invalid disparity ")

main_code("im0.png" ,"im1.png" ,parameters1)
main_code("im2.png" ,"im3.png" ,parameters2)

















