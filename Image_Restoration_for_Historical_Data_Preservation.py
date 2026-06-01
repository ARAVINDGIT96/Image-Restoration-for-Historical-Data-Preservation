import cv2
import numpy as np
import os

def restore_image(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    kernel_morph = cv2.getStructuringElement(cv2.MORPH_RECT, (8, 8))

    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel_morph)
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel_morph)

    enhanced = cv2.add(gray, tophat)
    enhanced = cv2.subtract(enhanced, blackhat)

    thresh = cv2.adaptiveThreshold(
        enhanced,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11,
        2
    )

    kernel = np.ones((3, 3), np.uint8)

    opening = cv2.morphologyEx(
        thresh,
        cv2.MORPH_OPEN,
        kernel,
        iterations=1
    )

    closing = cv2.morphologyEx(
        opening,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=1
    )

    edges = cv2.Canny(closing, 50, 150)

    mask = edges

    inpainted = cv2.inpaint(
        img,
        mask,
        inpaintRadius=3,
        flags=cv2.INPAINT_TELEA
    )

    sharpening_kernel = np.array(
        [[0, -1, 0],
         [-1, 5, -1],
         [0, -1, 0]]
    )

    sharp = cv2.filter2D(
        inpainted,
        cv2.CV_8U,
        sharpening_kernel
    )

    denoised = cv2.GaussianBlur(sharp, (5, 5), 0)

    sharpened = cv2.addWeighted(
        sharp,
        1.4,
        denoised,
        -0.4,
        0
    )

    return sharpened


def process_image(image_path):
    print(f"Processing Image: {image_path}")

    img = cv2.imread(image_path)

    if img is None:
        print("Error: Could not load image.")
        return

    restored = restore_image(img)

    # cv2.imshow("Original", img)

    combined = np.hstack((img, restored))

    cv2.imshow("Original vs Restored", combined)

    # cv2.imshow("Restored", restored)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    path = input("Enter image path: ").strip()

    if os.path.exists(path):
        process_image(path)
    else:
        print("Invalid file path or unsupported file type.")