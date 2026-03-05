from ultralytics import YOLO
import os
import cv2
import numpy as np

model = YOLO("/media/system/ZERBUIS_EXT_STOR/dcf-ai/runs/detect/the_aircrafts/weights/best.pt")

# images_dir = "/media/system/ZERBUIS_EXT_STOR/dcf-ai/car_dataset/test/images"
images_dir = '/media/system/ZERBUIS_EXT_STOR/dcf-ai/drone_detection_seq/ashut'

# sort images to preserve temporal order
image_paths = sorted([os.path.join(images_dir, p) for p in os.listdir(images_dir)])

for i in range(1, len(image_paths) - 1):

    image0 = cv2.imread(image_paths[i-1], cv2.IMREAD_GRAYSCALE)
    image1 = cv2.imread(image_paths[i], cv2.IMREAD_GRAYSCALE)
    image2 = cv2.imread(image_paths[i+1], cv2.IMREAD_GRAYSCALE)
    
    image0 = cv2.resize(image0, (640, 480))
    image1 = cv2.resize(image1, (640, 480))
    image2 = cv2.resize(image2, (640, 480))

    if image0 is None or image1 is None or image2 is None:
        continue

    # stack frames as 3-channel temporal input
    stacked = np.stack([image0, image1, image2], axis=-1)

    # run inference
    results = model(stacked)

    # draw detections
    plotted = results[0].plot()

    cv2.imshow("detections", plotted)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
        break

cv2.destroyAllWindows()