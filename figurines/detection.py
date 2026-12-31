"""Module 1: detection of the figurines of a photograph and coordinates of their crops."""
import numpy as np

from .config import CONFIDENCE, DETECTOR_SIDE, MARGIN
from .device import best_device


class Detector:
    """Ultralytics YOLO model, PyTorch checkpoint or exported ONNX file."""

    def __init__(self, weights, confidence=CONFIDENCE, side=DETECTOR_SIDE, device=None):
        from ultralytics import YOLO
        self.model, self.confidence, self.side = YOLO(str(weights), task="detect"), confidence, side
        self.device = device or ("cpu" if str(weights).endswith(".onnx") else best_device())

    def __call__(self, image):
        """List of (x1, y1, x2, y2, confidence) with the margin included, in pixels of `image`."""
        pixels = np.asarray(image)[:, :, ::-1]                      # BGR, as the training images
        result = self.model.predict(pixels, conf=self.confidence, imgsz=self.side, device=self.device, verbose=False)[0]
        boxes = []
        for (x1, y1, x2, y2), c in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()):
            dx, dy = (x2 - x1) * MARGIN, (y2 - y1) * MARGIN
            boxes.append((max(0, int(x1 - dx)), max(0, int(y1 - dy)),
                          min(image.width, int(x2 + dx)), min(image.height, int(y2 + dy)), float(c)))
        return boxes
