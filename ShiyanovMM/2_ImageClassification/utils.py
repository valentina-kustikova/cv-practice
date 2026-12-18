import cv2
import numpy as np
import matplotlib.pyplot as plt

def read_image(img_name):
    # Эта надстройка сделана на случай, если в названии файла изображения нашлись русские буквы (ХХС_4.jpg).
    with open(img_name, "rb") as file:
        file_bytes = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Не удалось прочитать файл (возможно, он поврежден): {img_name}")
    return img

def plot_histogram(ax, hist, title):
    ax.bar(range(len(hist)), hist, color='blue')
    ax.set_title(title)
    ax.set_xlabel("Номер слова")
    ax.set_ylabel("Частота")

def visualize_image_with_histogram(img, hist, predicted_class=None, save_path=None, show=False):

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    axes[0].imshow(img_rgb)
    title = ""
    if predicted_class:
        title += f"Предсказание: {predicted_class}"
    axes[0].set_title(title)
    axes[0].axis('off')
    plot_histogram(axes[1], hist, "Гистограмма")
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
    if show:
        plt.show()
        
    plt.close()