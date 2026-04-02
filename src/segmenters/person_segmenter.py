import numpy as np
from ultralytics import YOLO

class YoloPersonSegmenter:
    def __init__(self, 
                 model_path="yolo11n-seg.pt", 
                 is_cpu=True, 
                 conf: float = 0.5, 
                 imgsz: int = 640):
        self.model = YOLO(model_path)

        if is_cpu:
            self.model.to("cpu")
        
        self.conf = conf
        self.imgsz = imgsz

    def get_person_mask(self, 
                        frame: np.ndarray):
        '''
        return person mask
        '''
        
        h, w = frame.shape[:2]

        results = self.model(
            frame,
            conf=self.conf,
            imgsz=self.imgsz,
            verbose=False,
            retina_masks=True,
            classes=[0],   # person only
        )

        result = results[0] # person class
        full_mask = np.zeros((h, w), dtype=np.uint8)

        if result.masks is None or result.boxes is None:
            return full_mask

        masks = result.masks.data.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy()

        for i, cls_id in enumerate(classes):
            if int(cls_id) == 0:
                mask = (masks[i] > 0.5).astype(np.uint8) * 255
                full_mask = np.maximum(full_mask, mask)

        return full_mask