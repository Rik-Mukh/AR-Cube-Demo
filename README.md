# AR-Cube-Demo

A small AR demo that places a virtual 3D cube onto a real checkerboard by estimating the camera's position from a single image.

## Overview

This project demonstrates fundamental computer vision concepts:
- **Camera Calibration**: Compute intrinsic parameters (focal length, principal point) from checkerboard images
- **Pose Estimation**: Use the PnP (Perspective-n-Point) algorithm to determine camera position relative to the checkerboard
- **3D Projection**: Transform 3D world coordinates to 2D image pixels using the camera model

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/AR-Cube-Demo.git
cd AR-Cube-Demo

# Install dependencies
pip install -r requirements.txt
```

Requirements:
- Python 3.8+
- OpenCV 4.8+
- NumPy 1.24+
- PyYAML 6.0+

## Usage

### Step 1: Camera Calibration

First, capture 10-20 images of a checkerboard pattern from various angles. Then run:

```bash
python calibrate-camera.py --images_dir ./calibration-images --pattern_size 8x6 --square_size 30.0
```

**Arguments:**
- `--images_dir`: Folder containing checkerboard images (JPG, PNG, etc.)
- `--pattern_size`: Inner corners of the checkerboard (e.g., "8x6" means 8 columns × 6 rows of inner corners)
- `--square_size`: Physical size of each square in millimeters
- `--output`: Output file (default: `camera_calibration.yaml`)
- `--show_corners`: Display detected corners for verification

This produces `camera_calibration.yaml` containing the camera matrix and distortion coefficients.

### Step 2: Run AR Demo

**With webcam:**
```bash
python ar-cube-demo.py --calibration_file camera_calibration.yaml --input 0 --pattern_size 8x6 --square_size 30.0
```

**With an image:**
```bash
python ar-cube-demo.py --calibration_file camera_calibration.yaml --input test-image.jpg --pattern_size 8x6 --square_size 30.0
```

**Arguments:**
- `--calibration_file`: Path to calibration YAML file
- `--input`: `"0"` for webcam, or path to an image file
- `--pattern_size`: Same as used during calibration
- `--square_size`: Same as used during calibration
- `--cube_size`: Size of the cube in squares (default: 2)

**Controls (webcam mode):**
- `q` - Quit
- `c` - Toggle corner display
- `a` - Toggle axes display

## How It Works

### Camera Model

The camera projects 3D world points to 2D image pixels:

```
x_image = K @ [R | t] @ X_world
```

Where:
- `K` is the 3×3 intrinsic matrix: `[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]`
- `R` is the 3×3 rotation matrix (camera orientation)
- `t` is the 3×1 translation vector (camera position)
- `X_world` is a 3D point in world coordinates

### Calibration Process

1. Detect checkerboard corners using `cv2.findChessboardCorners()`
2. Refine to sub-pixel accuracy with `cv2.cornerSubPix()`
3. Solve for K and distortion using `cv2.calibrateCamera()`

### Pose Estimation (PnP)

Given known 3D points (checkerboard corners) and their 2D projections:
1. Use `cv2.solvePnP()` to find rotation and translation
2. Convert rotation vector to matrix with `cv2.Rodrigues()`

### Cube Rendering

1. Define cube vertices in checkerboard coordinates (base at z=0)
2. Project each vertex to 2D using manual projection:
   ```python
   X_cam = R @ X_world + t    # Transform to camera frame
   x_hom = K @ X_cam          # Apply intrinsics
   x_pix = x_hom[:2] / x_hom[2]  # Perspective divide
   ```
3. Draw edges connecting the projected vertices

## Project Structure

```
AR-Cube-Demo/
├── calibrate_camera.py   # Camera calibration script
├── ar_cube_demo.py       # Main AR demo
├── utils.py              # Helper functions (projection, geometry)
├── requirements.txt      # Python dependencies
├── README.md             # This file
└── camera_calibration.yaml  # Generated calibration file
```

## Tips for Good Calibration

1. **Use a flat checkerboard**: Print on rigid material or tape to a flat surface
2. **Capture diverse angles**: Include tilted views, not just frontal
3. **Fill the frame**: The checkerboard should cover different parts of the image
4. **Good lighting**: Avoid glare and shadows on the checkerboard
5. **10-20 images**: More images generally improve calibration accuracy
6. **Check reprojection error**: Should be < 0.5 pixels for good calibration

## Color Coding

The rendered cube uses color-coded edges:
- **Green**: Base edges (sitting on the checkerboard)
- **Blue**: Top edges
- **Red**: Vertical edges

Coordinate axes:
- **Red**: X-axis (along checkerboard width)
- **Green**: Y-axis (along checkerboard height)
- **Blue**: Z-axis (pointing up from the board)

## Troubleshooting

**"No checkerboard detected"**
- Ensure the entire pattern is visible
- Check that `--pattern_size` matches your checkerboard's inner corners
- Improve lighting conditions

**Cube appears distorted**
- Recalibrate with more/better images
- Make sure `--square_size` matches the actual physical size
- Check that calibration was done with the same camera

**Webcam doesn't open**
- Try different camera IDs (0, 1, 2...)
- Check camera permissions

## License

MIT License - See LICENSE file for details.
