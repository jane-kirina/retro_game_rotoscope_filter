import cv2
import numpy as np
import mediapipe as mp


class ContourRenderer:
    '''
    Final stylized renderer:
    - optional darkened background
    - white silhouette
    - white contour outline
    - optional pose overlay inside the person
    '''

    def __init__(
        self,
        background_darken_filter,
        silhouette_filter,
        outline_filter,
        draw_pose: bool = True,
        pose_line_thickness: int = 2,
        pose_circle_radius: int = 2
    ):
        self.background_darken_filter = background_darken_filter
        self.silhouette_filter = silhouette_filter
        self.outline_filter = outline_filter
        self.draw_pose = draw_pose
        self.pose_line_thickness = pose_line_thickness
        self.pose_circle_radius = pose_circle_radius

        self.mp_pose = mp.solutions.pose

    def _draw_pose(self, canvas: np.ndarray, pose_data: dict, mask: np.ndarray):
        landmarks = pose_data.get("landmarks")
        if landmarks is None:
            return canvas

        h, w = canvas.shape[:2]
        pts = {}

        for idx, lm in enumerate(landmarks.landmark):
            x = int(lm.x * w)
            y = int(lm.y * h)

            if 0 <= x < w and 0 <= y < h and mask[y, x] > 0:
                pts[idx] = (x, y)

        for start_idx, end_idx in self.mp_pose.POSE_CONNECTIONS:
            if start_idx in pts and end_idx in pts:
                cv2.line(
                    canvas,
                    pts[start_idx],
                    pts[end_idx],
                    (255, 255, 255),
                    self.pose_line_thickness
                )

        for point in pts.values():
            cv2.circle(
                canvas,
                point,
                self.pose_circle_radius,
                (255, 255, 255),
                -1
            )

        return canvas

    def apply(
        self,
        original_frame: np.ndarray,
        person_frame: np.ndarray,
        mask: np.ndarray,
        pose_data: dict
    ):
        base = self.background_darken_filter.apply(original_frame, mask)

        silhouette = self.silhouette_filter.apply(mask, original_frame.shape)
        outline = self.outline_filter.apply(mask, original_frame.shape)

        result = np.zeros_like(original_frame)
        result[:] = (0, 0, 0)

        result = cv2.addWeighted(result, 1.0, silhouette, 1.0, 0.0)
        result = cv2.addWeighted(result, 1.0, outline, 1.0, 0.0)

        if self.draw_pose:
            result = self._draw_pose(result, pose_data, mask)

        background_only = cv2.bitwise_and(base, base, mask=cv2.bitwise_not(mask))
        person_only = cv2.bitwise_and(result, result, mask=mask)

        final = cv2.add(background_only, person_only)
        return final