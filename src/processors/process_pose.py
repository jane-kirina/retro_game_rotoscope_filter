from src.processors.process_video import VideoProcessor

class PoseProcessor(VideoProcessor):
    def __init__(self, input_path, output_dir, pose_estimator, filter_, **kwargs):
        super().__init__(input_path, output_dir, **kwargs)
        self.pose_estimator = pose_estimator
        self.filter = filter_

    def process_frame(self, frame):
        pose_data = self.pose_estimator.estimate(frame)
        result = self.filter.apply(frame, pose_data)
        return result

    def close(self):
        if hasattr(self.pose_estimator, "close"):
            self.pose_estimator.close()