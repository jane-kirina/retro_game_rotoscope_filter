from pathlib import Path

# Custom
# - Processors
from src.processors.process_segmentation import SegmentationProcessor
from src.processors.process_pose import PoseProcessor

# - Detectoin of person
from src.segmenters.person_segmenter import YoloPersonSegmenter
from src.pose.pose_estimator import MediaPipePoseEstimator

# - Filters
from src.filters.highlight_person import HighlightPersonFilter
from src.filters.draw_filter import DrawPoseFilter

# Constants
VIDEO_DIR = Path('././data/video')
INPUT_VIDEO = VIDEO_DIR / "consuming_women" / "Consumin1967_edit.mp4"
OUTPUT_FILE = 'saved_video.mp4'
OUTPUT_DIR = VIDEO_DIR / "outputs"

def main():
    # Segmentation part
    segmenter = YoloPersonSegmenter(imgsz=480)

    filter = HighlightPersonFilter(background_darkness=0.25)

    processor = SegmentationProcessor(
        input_path=INPUT_VIDEO,
        output_dir=OUTPUT_DIR,
        output_file_name="saved_video.mp4",
        window_name="Segmentation",
        segmenter=segmenter,
        filter=filter
    )

    # processor.run(play_video=False, save_video=True)

    # MediaPipe Pose part
    pose_estimator = MediaPipePoseEstimator(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    pose_filter = DrawPoseFilter()

    processor = PoseProcessor(
        input_path=INPUT_VIDEO,
        output_dir=OUTPUT_DIR,
        output_file_name="saved_video.mp4",
        window_name="Pose",
        pose_estimator=pose_estimator,
        filter_=pose_filter,
    )

    try:
        processor.run(play_video=True, save_video=True)
    finally:
        processor.close()


if __name__ == "__main__":
    main()

