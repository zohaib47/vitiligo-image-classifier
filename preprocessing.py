import cv2
import numpy as np
from PIL import Image, ImageOps
from torchvision import transforms


def preprocess_photo(photo):
    rgb = np.asarray(ImageOps.exif_transpose(photo).convert("RGB"))
    ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    mask = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))

    def ellipse(size):
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))

    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ellipse(25))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, ellipse(7))
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    skin = np.zeros_like(mask)
    for contour in contours:
        if cv2.contourArea(contour) > 0.02 * mask.size:
            cv2.drawContours(skin, [cv2.convexHull(contour)], -1, 255, -1)

    skin = cv2.dilate(skin, ellipse(15))
    if np.count_nonzero(skin) / skin.size < 0.10:
        return Image.fromarray(rgb), False

    background = np.array([124, 116, 104], dtype=np.uint8)
    masked = np.where(skin[..., None] > 0, rgb, background)
    return Image.fromarray(masked), True


def image_transform(processor, training=False):
    operations = [transforms.Resize((224, 224))]

    if training:
        operations.append(transforms.RandomHorizontalFlip())

    operations.extend([
        transforms.ToTensor(),
        transforms.Normalize(processor.image_mean, processor.image_std),
    ])
    return transforms.Compose(operations)