import cv2
import numpy as np

'''
Filters for pipeline(segmentation + pose)
'''

class MaskPostProcessor:
    '''
    Cleans YOLO person mask:
    - threshold to binary
    - morphological open/close
    - optional blur for smoother edges
    '''

    def __init__(
        self,
        threshold: int = 127,
        open_kernel_size: int = 3,
        close_kernel_size: int = 7,
        blur_kernel_size: int = 5
    ):
        self.threshold = threshold
        self.open_kernel_size = open_kernel_size
        self.close_kernel_size = close_kernel_size
        self.blur_kernel_size = blur_kernel_size

    def apply(self, mask: np.ndarray):
        if mask is None:
            raise ValueError("MaskPostProcessor received None mask")

        if mask.dtype != np.uint8:
            mask = mask.astype(np.uint8)

        _, binary = cv2.threshold(mask, self.threshold, 255, cv2.THRESH_BINARY)

        open_kernel = np.ones((self.open_kernel_size, self.open_kernel_size), np.uint8)
        close_kernel = np.ones((self.close_kernel_size, self.close_kernel_size), np.uint8)

        cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, open_kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, close_kernel)

        if self.blur_kernel_size > 1:
            k = self.blur_kernel_size
            if k % 2 == 0:
                k += 1
            cleaned = cv2.GaussianBlur(cleaned, (k, k), 0)
            _, cleaned = cv2.threshold(cleaned, 127, 255, cv2.THRESH_BINARY)

        return cleaned

class EdgeOutlineFilter:
    '''
    Builds contour lines from the segmented person
    '''

    def __init__(self, thickness: int = 2):
        self.thickness = thickness

    def apply(self, mask: np.ndarray, frame_shape: tuple[int, int, int]):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        outline = np.zeros(frame_shape, dtype=np.uint8)
        cv2.drawContours(outline, contours, -1, (255, 255, 255), self.thickness)
        return outline


class SilhouetteFillFilter:
    '''
    Creates a filled white silhouette from the mask
    '''

    def apply(self, mask: np.ndarray, frame_shape: tuple[int, int, int]):
        silhouette = np.zeros(frame_shape, dtype=np.uint8)
        silhouette[mask > 0] = (255, 255, 255)
        return silhouette