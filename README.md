# AR-Cube-Demo

A small AR demo that places a virtual 3D cube or any other virtual object onto a real checkerboard by estimating the camera's position from a single image.

![AR-teapot](https://raw.githubusercontent.com/Rik-Mukh/AR-Cube-Demo/refs/heads/main/output/ar-teapot.jpg)
![AR-cube](https://raw.githubusercontent.com/Rik-Mukh/AR-Cube-Demo/refs/heads/main/output/ar-cube.jpg) 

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

**With a custom 3D model (OBJ file):**
```bash
python ar-cube-demo.py --calibration_file camera_calibration.yaml --input test-image.jpg --pattern_size 8x6 --square_size 30.0 --obj_file 3d-model/teapot.obj
```

**With axis flipping (for incorrectly oriented OBJ files):**
```bash
python ar-cube-demo.py --calibration_file camera_calibration.yaml --input test-image.jpg --pattern_size 8x6 --square_size 30.0 --obj_file model.obj --flip_axes xy
```

**With custom output path:**
```bash
python ar-cube-demo.py --calibration_file camera_calibration.yaml --input test-image.jpg --pattern_size 8x6 --square_size 30.0 --output output/my-output.jpg
```

**Arguments:**
- `--calibration_file`: Path to calibration YAML file
- `--input`: `"0"` for webcam, or path to an image file
- `--pattern_size`: Same as used during calibration
- `--square_size`: Same as used during calibration
- `--cube_size`: Size of the cube in squares (default: 2, only used if `--obj_file` is not provided)
- `--obj_file`: Optional path to OBJ file to render instead of the default cube
- `--flip_axes`: Flip OBJ model along specified axes (e.g., `"x"`, `"xy"`, `"xyz"`). Use when OBJ file has incorrect orientation. Valid characters: `x`, `y`, `z` in any combination
- `--output`: Output path for processed image (image mode only). If not specified, auto-generates from input filename (e.g., `input.jpg` → `input-output.jpg`)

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

### 3D Object Rendering

By default, the demo renders a cube, but you can also load custom 3D models from OBJ files.

**Cube Rendering:**
1. Define cube vertices in checkerboard coordinates (base at z=0)
2. Project each vertex to 2D using manual projection
3. Draw filled faces and edges

**OBJ File Support:**
1. Load vertices and faces from OBJ file
2. Optionally flip axes if the model is incorrectly oriented (using `--flip_axes`)
3. Normalize and center the mesh to fit the checkerboard scale
4. Project vertices using the same camera model
5. Render filled faces with the same purple color (#C878FF)

**Axis Flipping:**
If your OBJ file appears upside-down or mirrored, use the `--flip_axes` flag to correct the orientation.

**Coordinate System Reference:**
The checkerboard uses this coordinate system (visible as colored axes):
- **X-axis (Red)**: Points to the right (along checkerboard width)
- **Y-axis (Green)**: Points down/forward (along checkerboard height)
- **Z-axis (Blue)**: Points up (out of the board)

**Flip Directions:**
- `--flip_axes x` - Mirrors left-right (flips X coordinates: positive ↔ negative)
- `--flip_axes y` - Mirrors front-back (flips Y coordinates: positive ↔ negative)
- `--flip_axes z` - Flips upside-down (flips Z coordinates: positive ↔ negative)
- `--flip_axes xy` - Combines X and Y flips
- `--flip_axes xyz` - Flips all axes

**How to Determine Which Flip to Use:**
1. Run the demo without `--flip_axes` first
2. Observe how the model is oriented incorrectly:
   - If it's **mirrored left-right** → use `--flip_axes x`
   - If it's **mirrored front-back** → use `--flip_axes y`
   - If it's **upside-down** → use `--flip_axes z`
   - If it's **both mirrored and upside-down** → combine flags (e.g., `--flip_axes xz`)
3. The colored axes (X=Red, Y=Green, Z=Blue) help visualize the coordinate system

The projection math is the same for any 3D object:
```python
X_cam = R @ X_world + t    # Transform to camera frame
x_hom = K @ X_cam          # Apply intrinsics
x_pix = x_hom[:2] / x_hom[2]  # Perspective divide
```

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

The rendered 3D object uses a solid purple color (#C878FF) with darker edges for definition.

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
