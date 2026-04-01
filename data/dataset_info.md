# Dataset Description
## Overview

This project uses publicly available, copyright free archival video footage to demonstrate robustness of the pipeline across different visual domains

This allows evaluation of the model under varying lighting, contrast, and texture conditions

## Source

### Consuming Women (1967)
- **Type**: Color archival footage
- **Collection**: Prelinger Archives - a collection of ephemeral films, many of which are in the public domain and are freely available for reuse
- **Link**: https://archive.org/details/Consumin1967
- **License**: Public Domain

Used for:
- Color-based processing
- Testing segmentation under richer visual conditions
- Testing robustness to noise, grain, low-detail textures

### Night of the Living Dead (1968)
- **Type**: Black-and-white film
- **Director**: George A. Romero
- **Link - original quality**: https://archive.org/details/PhantasmagoriaTheater-NightOfTheLivingDead1968321
- **Link - Full HD**: https://archive.org/details/night-of-the-living-dead-1968-english
- **License**: Public Domain

Used for:
- High-contrast human silhouettes
- Testing robustness to noise, grain, low-detail textures

## Why these datasets?

These footages was selected because:

- Contains **human subjects** -> suitable for pose estimation tasks
- Has **distinct silhouettes and movements**
- Vintage style aligns with the **retro rotoscope / pixel-art transformation goal**

This setup helps evaluate:
- Generalization across domains
- Stability of pose estimation
- Visual quality of stylization

*In short: to evaluate the pipeline on both color and grayscale with different quality archival footage to test domain robustness*

## Preprocessing
The original video is used as input for the following pipeline:

1. Frame extraction
2. Human segmentation
3. Pose estimation
4. Stylization (retro filter / pixel art / vectorization)

## Notes
- Both videos are **public domain** and safe for reuse
  - It can be **freely used**, modified, and redistributed
  - It is **suitable** for open-source and portfolio projects
- No additional annotations are provided (unsupervised / inference-based pipeline)
- The goal is **inference-based transformation**, not supervised learning
- The video may contain **noise and film grain**, typical for archival footage

## Attribution
- [Prelinger Archives](https://archive.org/details/prelinger?tab=collection)


TODO: will be add https://archive.org/details/ThisisCo1961