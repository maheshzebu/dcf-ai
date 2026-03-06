import cv2
import os
from glob import glob

def main():

    # Folder containing image sequence
    image_dir = "/media/system/ZERBUIS_EXT_STOR/dcf-ai/datasets/drone_detection_seq/ashut"   # e.g. ./frames
    image_paths = sorted(
            [os.path.join(image_dir, p) for p in os.listdir(image_dir)],
            key=lambda x: int(os.path.splitext(os.path.basename(x))[0].split("_")[-1])
        )

    if len(image_paths) == 0:
        print("No images found.")
        return

    # Read first frame
    frame = cv2.imread(image_paths[0])
    frame = cv2.resize(frame, (1280, 720))
    if frame is None:
        print("Error reading first image")
        return


    # Select ROI
    bbox = cv2.selectROI("Select Object", frame, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow("Select Object")

    # Create tracker
    tracker = cv2.TrackerCSRT_create()

    # Initialize tracker
    tracker.init(frame, bbox)

    # Iterate through image sequence
    for img_path in image_paths[1:]:

        frame = cv2.imread(img_path)
        frame = cv2.resize(frame, (1280, 720))

        if frame is None:
            continue

        # Update tracker
        success, bbox = tracker.update(frame)

        if success:
            x, y, w, h = [int(v) for v in bbox]
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
            cv2.putText(frame, "Tracking", (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        else:
            cv2.putText(frame, "Lost", (50,50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

        cv2.imshow("CSRT Tracker", frame)

        key = cv2.waitKey(30)
        if key == ord('q'):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()