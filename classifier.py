"""
Person vs. object classification using YOLOv8n (COCO-pretrained,
CPU inference). Only called when the motion detector reports a
"medium" or "large" event - not on every frame - to keep CPU usage low.
"""

from ultralytics import YOLO

import config


class ObjectClassifier:
    def __init__(self, model_path=config.YOLO_MODEL_PATH):
        self.model = YOLO(model_path)

    def classify(self, frame, region=None):
        """
        Returns (label, confidence):
          - ("human", conf)        if a person is detected
          - ("<coco class>", conf) if some other object is confidently
                                     recognised (e.g. "backpack", "dog")
          - ("object", 0.0)        if motion was real but nothing was
                                     confidently recognised

        `region` is an optional (x, y, w, h) crop, useful if you want
        faster inference by only looking where the motion happened.
        Left as None by default because cropping to just the moving
        part of a person (e.g. only their legs) can hurt accuracy.
        """
        roi = frame
        if region is not None:
            x, y, w, h = region
            cropped = frame[max(0, y):y + h, max(0, x):x + w]
            if cropped.size > 0:
                roi = cropped

        results = self.model.predict(roi, verbose=False, conf=config.YOLO_CONF_THRESHOLD)
        boxes = results[0].boxes

        if boxes is None or len(boxes) == 0:
            return "object", 0.0

        best_person = None
        best_other = None
        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            name = self.model.names[cls_id]
            if name == config.PERSON_CLASS_NAME:
                if best_person is None or conf > best_person[1]:
                    best_person = (name, conf)
            else:
                if best_other is None or conf > best_other[1]:
                    best_other = (name, conf)

        if best_person:
            return "human", best_person[1]
        if best_other:
            return best_other[0], best_other[1]
        return "object", 0.0
