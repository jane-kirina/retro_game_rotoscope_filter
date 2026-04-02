from dataclasses import dataclass

'''
For the project, Dataclass will be used:
- Clean structure + typed fields (great for CV)
- Easy to extend 
- you can add more funcs
'''

@dataclass
class VideoInfo:
    frame_count: int
    fps: float
    width: int
    height: int
    delay_option: int = 1000

    @property
    def delay(self) -> int:
        # if self.fps <= 0:
            # return 30
        return int(self.delay_option / self.fps)
    
    @property
    def resolution(self) -> tuple[int, int]:
        return (self.width, self.height)