import os
import cv2


def read_image(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Error: file '{file_path}' not found.")

    img = cv2.imread(file_path)
    if img is None:
        raise ValueError(f"Error: file '{file_path}' is corrupted or not an image.")

    return img