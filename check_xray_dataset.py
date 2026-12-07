
import os
import glob
import cv2

IMAGE_DIR = "dataset/images/archive/images/images_normalized"

def check_dataset():

    image_paths = []

    for extension in ["*.png", "*.jpg", "*.jpeg"]:

        image_paths.extend(
            glob.glob(
                os.path.join(IMAGE_DIR, extension)
            )
        )

    print("CHEST X-RAY DATASET")
    print("-------------------")

    print("Total images:", len(image_paths))

    if len(image_paths) == 0:
        print("No images found. Check the folder path.")
        return

    image = cv2.imread(image_paths[0])

    if image is not None:
        print("First image loaded successfully!")
        print("Image dimensions:", image.shape)
        print("Image name:", os.path.basename(image_paths[0]))
    else:
        print("Unable to read the first image.")

if __name__ == "__main__":
    check_dataset()