import cv2
import mediapipe as mp

class MediaPipePoseEstimator:
    def __init__(self, 
                static_image_mode: bool = False,
                model_complexity: int = 1,
                enable_segmentation: bool = False,
                min_detection_confidence: float = 0.5,
                min_tracking_confidence: float = 0.5):
           self.mp_pose = mp.solutions.pose

           self.pose = self.mp_pose.Pose(
                static_image_mode=static_image_mode,
                model_complexity=model_complexity,
                enable_segmentation=enable_segmentation,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence
            )

    def estimate(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose.process(rgb)

        landmarks = results.pose_landmarks
        segmentation_mask = getattr(results, "segmentation_mask", None)

        return {
            "landmarks": landmarks,
            "segmentation_mask": segmentation_mask,
            "raw_results": results
        }
  
    def close(self):
        self.pose.close()

