import mediapipe as mp

# draw skeleton
class DrawPoseFilter:
    def __init__(self):
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_pose = mp.solutions.pose
    
    def apply(self, frame, pose_data):
        landmarks = pose_data["landmarks"]

        if landmarks is not None:
            self.mp_drawing.draw_landmarks(
                frame,
                landmarks,
                self.mp_pose.POSE_CONNECTIONS
            )

        return frame