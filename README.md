# Retro Game Rotoscope Filter

(Retro Rotoscope Filter for Human Video)
### **[project in the process]**

## The goal
Built computer vision pipeline that converts human video into retro-style animation using **human segmentation, pose estimation, contour-based rendering, and temporal smoothing**. Implemented offline video modes, optimized frame processing, and evaluated visual quality and performance with FPS/latency benchmarks

- **Keywords**: *segmentation + pose + stylized contour/vector render*
- **Input**: video 
- **Output**: stylized character in the style of a retro game / Prince of Persia / rotoscope
- **For README**:Side-by-side demo generator (original - pose - mask - final)

## Tech stack
- Python, OpenCV. NumPy
- YOLO segmentation
- MediaPipe Pose
- Ultralytics segmentation + pose
- (optional) ffmpeg/moviepy for export

Modes:
- Contour Mode - main
- Pixel Mode - additional
- (optional) Low-poly / simplified contour
- (optional) Neon outline

## Data

See [data/video/README.md](data/dataset_info.md) for dataset details and licensing

## Architecture / Scope
General pipeline:
1. **Human segmentation** — separate a person from the background
2. **Pose estimation** — obtain keypoints/skeleton
3. **Stylization layer**:
	- either **pixel-art sprite render**
	- or **vector silhouette / contour animation**
4. **Temporal smoothing** — to prevent jitter between frames
5. **Additional**: export animation as sprite sheet / GIF / video


### MVP
- load video
- run human segmentation
- run pose estimation
- draw stylized contour output, retro outline style
- output video
- save result video

### Then
- temporal smoothing for landmarks/mask
- pixel-style mode, palette reduction, retro palette
- outline thickness tuning
- fps/latency measurement
- pixel-art mode
- side-by-side demo video & comparison

### Optional, after the main tasks
- sprite-sheet export
- keyboard controls for style mode switching
- Low-poly / simplified contour
- Neon outline


## Dev log

| Day   | What has been done                                                                                                                                                                                                                                                                                                                                    | Time |
| ----- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---- |
| **1** | Created a repo<br>Project structure, <br>Added datasets(video)<br>Selected stack<br>Added simple functions to read, play and save video                                                                                                                                                                                                               | 4h   |
| 2     | Changed architecture of code<br>Research: YOLO Segmentation and MediaPipe Pose<br><br>Added segmentation:<br>- connect the model<br>- get a mask<br><br>Added Pose estimation:<br>- Video with skeleton overlay<br><br>Added segmentation + pose to pipeline<br><br>Added filter<br>- remove the background<br>- highlight person<br>- draw keypoints | 6h   |
|       |                                                                                                                                                                                                                                                                                                                                                       |      |


