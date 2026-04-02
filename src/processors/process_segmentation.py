from src.processors.process_video import VideoProcessor

# Class to connect segmentation + visual effect
class SegmentationProcessor(VideoProcessor):
    def __init__(self, input_path, output_dir, segmenter, filter, **kwargs):
        super().__init__(input_path, output_dir, **kwargs)
        self.segmenter = segmenter
        self.filter = filter

    def process_frame(self, frame):
        mask = self.segmenter.get_person_mask(frame)
        result = self.filter.apply(frame, mask)
        return result