# Pipeline of segmentation + pose estimator
import cv2

# Custom
from src.processors.process_video import VideoProcessor
'''
Single completed pipeline:
frame
  -> YOLO person mask
  -> mask cleanup
  -> person crop
  -> MediaPipe pose
  -> stylized renderer
'''
class PipelineProcessor(VideoProcessor):
    def __init__(self, 
                 input_path, 
                 output_dir, 
                 segmenter, 
                 pose_estimator, 
                 renderer, 
                 mask_postprocessor=None,
                 person_highlight_filter=None,
                 **kwargs):
        super().__init__(
            input_path=input_path,
            output_dir=output_dir,
            **kwargs
            )
        self.segmenter = segmenter
        self.pose_estimator = pose_estimator
        self.renderer = renderer
        self.mask_postprocessor = mask_postprocessor
        self.person_highlight_filter = person_highlight_filter

    def process_frame(self, frame):
        mask = self.segmenter.get_person_mask(frame)

        if self.mask_postprocessor is not None:
            mask = self.mask_postprocessor.apply(mask)
            
        if self.person_highlight_filter is not None:
            person_frame = self.person_highlight_filter.apply(frame, mask)
        else:
            person_frame = cv2.bitwise_and(frame, frame, mask=mask)

        pose_data = self.pose_estimator.estimate(person_frame)

        result = self.renderer.apply(
            original_frame=frame,
            person_frame=person_frame,
            mask=mask,
            pose_data=pose_data
        )
        return result

    def close(self):
        if hasattr(self.pose_estimator, "close"):
            self.pose_estimator.close()