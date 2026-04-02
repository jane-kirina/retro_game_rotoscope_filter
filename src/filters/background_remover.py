import cv2

class BackgroundRemover:
    def apply(self, frame, mask):
        return cv2.bitwise_and(frame, frame, mask=mask)