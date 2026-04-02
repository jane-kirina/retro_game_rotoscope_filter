import cv2
import numpy as np

class HighlightPersonFilter:
    '''
    Darkens background but keeps person visible
    '''

    def __init__(self, 
                 background_darkness: float = 0.25):
        self.background_darkness = background_darkness

    def apply(self, frame, mask):
        dark_bg = (frame * self.background_darkness).astype(np.uint8)

        person = cv2.bitwise_and(frame, frame, mask=mask)
        background = cv2.bitwise_and(
            dark_bg,
            dark_bg,
            mask=cv2.bitwise_not(mask)
        )

        return cv2.add(person, background)