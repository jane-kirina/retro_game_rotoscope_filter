import cv2
from pathlib import Path

# Custom
from src.video_info import VideoInfo

# Constants
VIDEO_DIR = Path('././data/video')
OUTPUT_DIR = VIDEO_DIR / 'outputs'

'''
Base class with I/O logic:
- open video
- read frames
- play
- save
- run loop
- call process_frame(frame)
'''
class VideoProcessor:
    def __init__(self,
                 input_path: Path,
                 output_dir: Path,
                 output_file_name: str = 'saved_video.mp4',
                 window_name: str = 'Video'):
        self.input_path = Path(input_path)
        self.output_dir = Path(output_dir)
        self.output_file_name = output_file_name
        self.window_name = window_name

    def open_video(self) -> cv2.VideoCapture:
        v_cap = cv2.VideoCapture(str(self.input_path))

        # Check if the video was opened successfully
        if not v_cap.isOpened():
            print(f"Error: Could not open video file: {self.input_path}")
            return None

        print("Video file opened")

        return v_cap

    def get_video_info(self, 
                       v_cap: cv2.VideoCapture
                       ) -> VideoInfo:
        # Get video properties (e.g., frame count and frame width)
        return VideoInfo(
            frame_count = int(v_cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            fps = v_cap.get(cv2.CAP_PROP_FPS),
            width = int(v_cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height = int(v_cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )

    def create_writer(self, 
                      info: VideoInfo
                      ) -> cv2.VideoWriter:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        output_path = self.output_dir / self.output_file_name

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            str(output_path),
            fourcc,
            info.fps,
            info.resolution,
        )

        if not writer.isOpened():
            raise ValueError(f"Could not create video writer: {output_path}")

        return writer

    def process_frame(self, frame):
        # Filter logic. For now, returns original frame unchanged
        return frame
    
    def close(self):
        # For modules like MediaPipe
        pass

    def play(self):
        v_cap = self.open_video()

        if v_cap is None:
            return

        vid_info = self.get_video_info(v_cap)

        print(
            f"Video opened: {self.input_path}\n"
            f"Total frames: {vid_info.frame_count}, "
            f"FPS: {vid_info.fps}, "
            f"Size: {vid_info.width}x{vid_info.height}"
        )

        # Read and display video
        while True:
            ret, frame = v_cap.read()
            if not ret:
                print("End of video or error occurred")
                break

            processed_frame = self.process_frame(frame)

            cv2.imshow(self.window_name, processed_frame)

            if cv2.waitKey(vid_info.delay) & 0xFF == ord('q'):
                break
            
        # Release the video capture object and close any OpenCV windows
        v_cap.release()
        cv2.destroyAllWindows()

    def save(self):
        v_cap = self.open_video()
        info = self.get_video_info(v_cap)
        writer = self.create_writer(info)

        output_path = self.output_dir / self.output_file_name

        if v_cap is None:
            return

        frame_id = 0

        while True:
            ret, frame = v_cap.read()
            if not ret:
                break

            # ---
            # progress of saving video, manual log/check
            writer.write(processed_frame)
            frame_id += 1
            
            if frame_id % 100 == 0:
                print(f"Processed {frame_id}/{info.frame_count}")  
            # ---

            processed_frame = self.process_frame(frame)
            writer.write(processed_frame)

        writer.release()
        v_cap.release()
        print(f"Video saved to: {output_path}")


    def run(self, 
            play_video: bool = True, 
            save_video: bool = True):
        # Play video and save it

        if play_video:
            self.play()

        if save_video:
            self.save()

