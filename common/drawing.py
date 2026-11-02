"""Drawing detections on an image."""
import colorsys
import zlib

import cv2


def color_for_label(label):
    """Fixed BGR colour per label (CRC32 hash of the text), identical in every run."""
    hue = (zlib.crc32(label.encode()) % 360) / 360.0
    red, green, blue = colorsys.hsv_to_rgb(hue, 0.9, 0.9)
    return int(blue * 255), int(green * 255), int(red * 255)


def draw_detections(image, detections, show_score=True):
    annotated = image.copy()
    for detection in detections:
        x, y, width, height = (int(value) for value in detection["box"])
        color = color_for_label(detection["label"])
        cv2.rectangle(annotated, (x, y), (x + width, y + height), color, 2)
        text = detection["label"]
        if show_score:
            text += f' {detection["score"]:.2f}'
        cv2.putText(annotated, text, (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, color, 1, cv2.LINE_AA)
    return annotated
