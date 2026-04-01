from pathlib import Path

# Custom
from src.io.process_video import VideoProessor

# Constants
VIDEO_DIR = Path('././data/video')
INPUT_VIDEO = VIDEO_DIR / "consuming_women" / "Consumin1967_edit.mp4"
OUTPUT_FILE = 'saved_video.mp4'
OUTPUT_DIR = VIDEO_DIR / "outputs"

def main():
    processor = VideoProessor(
        input_path=INPUT_VIDEO,
        output_dir=OUTPUT_DIR,
        output_file_name="saved_video.mp4",
    )
    processor.run(play_video=True, save_video=True)

if __name__ == "__main__":
    main()

