from pathlib import Path

# Custom
# - Processors
from src.processors.process_pipeline import PipelineProcessor

# - Detectoin of person
from src.segmenters.person_segmenter import YoloPersonSegmenter
from src.pose.pose_estimator import MediaPipePoseEstimator

# - Filters
from src.filters.highlight_person import HighlightPersonFilter
from src.filters.background_remover import BackgroundRemover

from src.filters.pipeline_filters import (
    MaskPostProcessor,
    EdgeOutlineFilter,
    SilhouetteFillFilter
)

# - renders
from src.renderers.contour_renderer import ContourRenderer

# Constants
VIDEO_DIR = Path('././data/video')
INPUT_VIDEO = VIDEO_DIR / "consuming_women" / "Consumin1967_edit.mp4"
OUTPUT_FILE = 'saved_video.mp4'
OUTPUT_DIR = VIDEO_DIR / "outputs"

def main():
    # Detectoin of person
    # - Segmentation part
    segmenter = YoloPersonSegmenter(imgsz=480)
    # - MediaPipe Pose part
    pose_estimator = MediaPipePoseEstimator()

    # Filters for pipeline
    mask_postprocessor = MaskPostProcessor()
    person_highlight_filter = HighlightPersonFilter()
    background_filter = BackgroundRemover()
    silhouette_filter = SilhouetteFillFilter()
    outline_filter = EdgeOutlineFilter(thickness=2)

    renderer = ContourRenderer(
        background_darken_filter=background_filter,
        silhouette_filter=silhouette_filter,
        outline_filter=outline_filter
    )

    processor = PipelineProcessor(
        input_path=INPUT_VIDEO,
        output_dir=OUTPUT_DIR,
        output_file_name="pipeline.mp4",
        window_name="Segmentation + Pose",
        segmenter=segmenter,
        pose_estimator=pose_estimator,
        renderer=renderer,
        mask_postprocessor=mask_postprocessor,
        person_highlight_filter=person_highlight_filter
    )

    processor.run(play_video=False)
    processor.close()

if __name__ == "__main__":
    main()

