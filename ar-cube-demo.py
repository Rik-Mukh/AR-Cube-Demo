#!/usr/bin/env python3
"""
AR Cube Demo - Augmented Reality 3D Object on Checkerboard.

This script demonstrates core computer vision concepts:
1. Camera calibration loading (intrinsic parameters)
2. Pose estimation using PnP (Perspective-n-Point)
3. 3D-to-2D projection using the camera model

A 3D object (default cube or custom OBJ file) is rendered on top of a detected 
checkerboard pattern, demonstrating how AR systems overlay virtual objects on real scenes.

Usage:
    # With webcam (default cube)
    python ar_cube_demo.py \
        --calibration_file camera_calibration.yaml \
        --input 0 \
        --pattern_size 9x7 \
        --square_size 30.0
    
    # With image file and custom OBJ model
    python ar_cube_demo.py \
        --calibration_file camera_calibration.yaml \
        --input test.jpg \
        --pattern_size 9x7 \
        --square_size 30.0 \
        --obj_file model.obj
"""

from typing import Any, Optional, Tuple
import cv2
import numpy as np
import yaml
import argparse
import os
from utils import (
    create_object_points,
    create_cube_vertices,
    get_cube_edges,
    get_edge_color,
    create_axis_points,
    project_point,
    project_points,
    parse_pattern_size,
)


def load_obj_file(filepath: str) -> Tuple[np.ndarray, list]:
    """
    Load vertices and faces from an OBJ file.
    
    Args:
        filepath: Path to OBJ file
    
    Returns:
        Tuple (vertices, faces):
        - vertices: Nx3 numpy array of 3D coordinates
        - faces: List of faces, each face is a list of vertex indices
    """
    vertices = []
    faces = []
    
    try:
        with open(filepath, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                
                if line.startswith('v '):  # Vertex
                    parts = line.split()
                    if len(parts) >= 4:
                        vertices.append([
                            float(parts[1]), 
                            float(parts[2]), 
                            float(parts[3])
                        ])
                elif line.startswith('f '):  # Face
                    parts = line.split()[1:]
                    # OBJ uses 1-indexed, and may have texture/normal indices
                    # Format: "f v1/vt1/vn1 v2/vt2/vn2 ..." or "f v1 v2 v3"
                    face = []
                    for p in parts:
                        # Take only the vertex index (first number before '/')
                        vertex_idx = int(p.split('/')[0]) - 1  # Convert to 0-indexed
                        face.append(vertex_idx)
                    if len(face) >= 3:  # Only add faces with at least 3 vertices
                        faces.append(face)
        
        if len(vertices) == 0:
            raise ValueError(f"No vertices found in OBJ file: {filepath}")
        if len(faces) == 0:
            raise ValueError(f"No faces found in OBJ file: {filepath}")
        
        return np.array(vertices, dtype=np.float32), faces
        
    except FileNotFoundError:
        raise FileNotFoundError(f"OBJ file not found: {filepath}")
    except Exception as e:
        raise ValueError(f"Error loading OBJ file {filepath}: {e}")


def flip_mesh_axes(vertices: np.ndarray, flip_axes: str) -> np.ndarray:
    """
    Flip/reflect mesh vertices along specified axes.
    
    The coordinate system used:
    - X-axis: Points right (along checkerboard width) - Red axis
    - Y-axis: Points down/forward (along checkerboard height) - Green axis
    - Z-axis: Points up (out of the board) - Blue axis
    
    Flipping behavior:
    - Flip X: Mirrors left-right (positive X -> negative X)
    - Flip Y: Mirrors front-back (positive Y -> negative Y)
    - Flip Z: Flips upside-down (positive Z -> negative Z)
    
    Args:
        vertices: Nx3 array of mesh vertices
        flip_axes: String specifying which axes to flip (e.g., "x", "xy", "xyz")
                   Valid characters: 'x', 'y', 'z' (case-insensitive)
    
    Returns:
        Flipped vertices
    """
    if not flip_axes:
        return vertices
    
    flipped = vertices.copy()
    flip_axes_lower = flip_axes.lower()
    
    if 'x' in flip_axes_lower:
        flipped[:, 0] = -flipped[:, 0]  # Flip X axis
    if 'y' in flip_axes_lower:
        flipped[:, 1] = -flipped[:, 1]  # Flip Y axis
    if 'z' in flip_axes_lower:
        flipped[:, 2] = -flipped[:, 2]  # Flip Z axis
    
    return flipped


def normalize_and_center_mesh(vertices: np.ndarray, target_size: float) -> np.ndarray:
    """
    Normalize mesh to fit within target_size and center it at origin.
    
    Args:
        vertices: Nx3 array of vertices
        target_size: Target size in mm (e.g., cube_size * square_size)
    
    Returns:
        Normalized and centered vertices
    """
    # Center the mesh at origin
    center = np.mean(vertices, axis=0)
    centered = vertices - center
    
    # Find the maximum extent
    max_extent = np.max(np.abs(centered))
    
    if max_extent > 0:
        # Scale to fit within target_size
        scale = target_size / max_extent
        normalized = centered * scale
    else:
        normalized = centered
    
    return normalized


def draw_mesh(img, K, R, t, vertices, faces, color=(255, 120, 200), draw_edges=True):
    """
    Draw a 3D mesh on the image using the estimated pose.
    
    Args:
        img: Image to draw on (modified in place)
        K: 3x3 camera intrinsic matrix
        R: 3x3 rotation matrix (from Rodrigues)
        t: 3x1 translation vector
        vertices: Nx3 array of mesh vertices
        faces: List of faces, each face is a list of vertex indices
        color: BGR color tuple for the mesh
        draw_edges: Whether to draw edges
    
    Returns:
        Image with mesh drawn
    """
    # Project all vertices to 2D
    points_2d = project_points(K, R, t, vertices)
    points_2d = points_2d.astype(int)
    
    # Draw filled faces
    for face in faces:
        if len(face) >= 3:
            # Get the vertices for this face
            face_points = np.array([points_2d[i] for i in face if i < len(points_2d)], 
                                 dtype=np.int32)
            if len(face_points) >= 3:
                cv2.fillPoly(img, [face_points], color, cv2.LINE_AA)
    
    # Draw edges for definition (slightly darker than fill color)
    if draw_edges:
        edge_color = (200, 90, 160)  # Darker shade for edges
        for face in faces:
            if len(face) >= 3:
                face_points = [points_2d[i] for i in face if i < len(points_2d)]
                # Draw edges of each face
                for i in range(len(face_points)):
                    pt1 = tuple(face_points[i])
                    pt2 = tuple(face_points[(i + 1) % len(face_points)])
                    cv2.line(img, pt1, pt2, edge_color, 2, cv2.LINE_AA)
    
    return img


def load_calibration(calibration_file):
    """
    Load camera calibration from YAML file.
    
    Args:
        calibration_file: Path to calibration YAML file
    
    Returns:
        Tuple (camera_matrix, dist_coeffs) or None if loading fails
    """
    if not os.path.exists(calibration_file):
        print(f"Error: Calibration file '{calibration_file}' not found")
        return None
    
    try:
        with open(calibration_file, 'r') as f:
            data = yaml.safe_load(f)
        
        # Convert lists back to numpy arrays
        camera_matrix = np.array(data['camera_matrix'], dtype=np.float64)
        dist_coeffs = np.array(data['dist_coeffs'], dtype=np.float64)
        
        print(f"Loaded calibration from '{calibration_file}'")
        print(f"  Image size: {data['image_width']} x {data['image_height']}")
        print(f"  Focal length: ({camera_matrix[0,0]:.1f}, {camera_matrix[1,1]:.1f}) pixels")
        print(f"  Principal point: ({camera_matrix[0,2]:.1f}, {camera_matrix[1,2]:.1f})")
        
        return camera_matrix, dist_coeffs
        
    except Exception as e:
        print(f"Error loading calibration: {e}")
        return None


def translate_cube_vertices(cube_vertices, offset_x, offset_y):
    """
    Translate cube vertices to a new position on the checkerboard.
    
    Args:
        cube_vertices: 8x3 array of cube vertices
        offset_x: X offset in mm (along checkerboard width)
        offset_y: Y offset in mm (along checkerboard height)
    
    Returns:
        Translated 8x3 array of cube vertices
    """
    translated = cube_vertices.copy()
    translated[:, 0] += offset_x  # Translate X
    translated[:, 1] += offset_y  # Translate Y
    return translated


def draw_cube(img, K, R, t, cube_vertices, use_manual_projection=True):
    """
    Draw a 3D cube on the image using the estimated pose.
    
    Args:
        img: Image to draw on (modified in place)
        K: 3x3 camera intrinsic matrix
        R: 3x3 rotation matrix (from Rodrigues)
        t: 3x1 translation vector
        cube_vertices: 8x3 array of cube vertices in 3D
        use_manual_projection: If True, use our manual projection function
    
    Returns:
        Image with cube drawn
    """
    # Project all cube vertices to 2D
    if use_manual_projection:
        # Use our manual projection to demonstrate the math
        points_2d = project_points(K, R, t, cube_vertices)
    else:
        # Alternative: use OpenCV's projectPoints
        rvec, _ = cv2.Rodrigues(R)
        points_2d, _ = cv2.projectPoints(
            cube_vertices, rvec, t, K, None
        )
        points_2d = points_2d.reshape(-1, 2)
    
    # Convert to integer pixel coordinates
    points_2d = points_2d.astype(int)
    
    # Color: #C878FF in RGB = (200, 120, 255), convert to BGR = (255, 120, 200)
    cube_color = (255, 120, 200)
    
    # Define the 6 faces of the cube
    # Each face is defined by 4 vertices in counter-clockwise order
    faces = [
        [0, 1, 2, 3],  # Base (bottom face)
        [4, 5, 6, 7],  # Top face
        [0, 1, 5, 4],  # Front face
        [2, 3, 7, 6],  # Back face
        [0, 3, 7, 4],  # Left face
        [1, 2, 6, 5],  # Right face
    ]
    
    # Draw filled faces
    for face in faces:
        # Get the 4 vertices for this face
        face_points = np.array([points_2d[i] for i in face], dtype=np.int32)
        # Draw filled polygon
        cv2.fillPoly(img, [face_points], cube_color, cv2.LINE_AA)
    
    # Draw edges for definition (slightly darker than fill color)
    edge_color = (200, 90, 160)  # Darker shade for edges
    edges = get_cube_edges()
    for v1, v2, edge_type in edges:
        pt1 = tuple(points_2d[v1])
        pt2 = tuple(points_2d[v2])
        cv2.line(img, pt1, pt2, edge_color, 2, cv2.LINE_AA)
    
    return img


def draw_axes(img, K, R, t, axis_points):
    """
    Draw coordinate axes on the image.
    
    X-axis: Red
    Y-axis: Green  
    Z-axis: Blue
    
    Args:
        img: Image to draw on (modified in place)
        K: Camera intrinsic matrix
        R: Rotation matrix
        t: Translation vector
        axis_points: 4x3 array (origin, X, Y, Z endpoints)
    
    Returns:
        Image with axes drawn
    """
    # Project axis points to 2D
    points_2d = project_points(K, R, t, axis_points)
    points_2d = points_2d.astype(int)
    
    origin = tuple(points_2d[0])
    x_end = tuple(points_2d[1])
    y_end = tuple(points_2d[2])
    z_end = tuple(points_2d[3])
    
    # Draw axes (BGR colors)
    cv2.line(img, origin, x_end, (0, 0, 255), 6, cv2.LINE_AA)  # X = Red
    cv2.line(img, origin, y_end, (0, 255, 0), 6, cv2.LINE_AA)  # Y = Green
    cv2.line(img, origin, z_end, (255, 0, 0), 6, cv2.LINE_AA)  # Z = Blue
    
    # Label axes (BGR colors) - offset to the right
    label_offset = 25
    x_label_pos = (x_end[0] + label_offset, x_end[1])
    y_label_pos = (y_end[0] + label_offset, y_end[1])
    z_label_pos = (z_end[0] + label_offset, z_end[1])
    cv2.putText(img, 'X', x_label_pos, cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 6)
    cv2.putText(img, 'Y', y_label_pos, cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 6)
    cv2.putText(img, 'Z', z_label_pos, cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 0, 0), 6)
    
    return img


def process_frame(frame, K, dist_coeffs, pattern_size, square_size, 
                  cube_size_squares=2, draw_corners=True, draw_axis=True,
                  mesh_vertices=None, mesh_faces=None, flip_axes=""):
    """
    Process a single frame: detect checkerboard, estimate pose, draw 3D object.
    
    This is the main AR pipeline:
    1. Detect checkerboard corners (feature detection)
    2. Solve PnP to get camera pose (where is the camera relative to the board?)
    3. Project 3D object vertices to 2D (rendering)
    
    Args:
        frame: Input image (BGR)
        K: Camera intrinsic matrix
        dist_coeffs: Distortion coefficients
        pattern_size: Checkerboard inner corners (cols, rows)
        square_size: Physical size of each square
        cube_size_squares: Size of cube in squares (used if mesh_vertices is None)
        draw_corners: Whether to draw detected corners
        draw_axis: Whether to draw coordinate axes
        mesh_vertices: Optional Nx3 array of mesh vertices (if None, uses cube)
        mesh_faces: Optional list of mesh faces (if None, uses cube)
        flip_axes: String specifying which axes to flip (e.g., "x", "xy", "xyz")
    
    Returns:
        Tuple (output_frame, success_flag)
    """
    output = frame.copy()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Step 1: Find checkerboard corners
    ret, corners = cv2.findChessboardCorners(
        gray, pattern_size,
        cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK + cv2.CALIB_CB_NORMALIZE_IMAGE
    )
    
    if not ret:
        # No checkerboard found - show message
        cv2.putText(output, "No checkerboard detected", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        return output, False
    
    # Refine corner positions to sub-pixel accuracy
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    
    # Draw detected corners if requested
    if draw_corners:
        cv2.drawChessboardCorners(output, pattern_size, corners_refined, ret)
    
    # Step 2: Solve PnP (Perspective-n-Point) problem
    # Given: 2D image points (corners) and 3D world points (on checkerboard)
    # Find: Camera rotation and translation relative to checkerboard
    
    # Create 3D object points (checkerboard lies on z=0 plane)
    obj_points = create_object_points(pattern_size, square_size)
    
    # solvePnP returns:
    # - rvec: rotation vector (axis-angle representation)
    # - tvec: translation vector (position of checkerboard origin in camera coords)
    success, rvec, tvec = cv2.solvePnP(
        obj_points,
        corners_refined,
        K,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )
    
    if not success:
        cv2.putText(output, "PnP solve failed", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        return output, False
    
    # Convert rotation vector to rotation matrix using Rodrigues formula
    # R = I + sin(theta) * K + (1 - cos(theta)) * K^2
    # where K is the skew-symmetric matrix of the rotation axis
    R, _ = cv2.Rodrigues(rvec)
    
    # Step 3: Create and project 3D object at center
    cols, rows = pattern_size
    
    # Calculate center position
    # Pattern size is inner corners, so we have (cols-1) and (rows-1) squares
    max_x = (cols - 1) * square_size
    max_y = (rows - 1) * square_size
    center_x = max_x / 2.0
    center_y = max_y / 2.0
    
    # Color: #C878FF in RGB = (200, 120, 255), convert to BGR = (255, 120, 200)
    object_color = (255, 120, 200)
    
    if mesh_vertices is not None and mesh_faces is not None:
        # Use provided mesh
        # Apply axis flips if specified
        if flip_axes:
            mesh_vertices = flip_mesh_axes(mesh_vertices, flip_axes)
        
        # Normalize and center the mesh
        cube_size = cube_size_squares * square_size
        normalized_vertices = normalize_and_center_mesh(mesh_vertices, cube_size)
        
        # Translate to center of checkerboard
        centered_vertices = normalized_vertices.copy()
        centered_vertices[:, 0] += center_x
        centered_vertices[:, 1] += center_y
        
        # Draw mesh
        output = draw_mesh(output, K, R, tvec, centered_vertices, mesh_faces, 
                         color=object_color, draw_edges=True)
    else:
        # Use default cube
        base_cube = create_cube_vertices(square_size, cube_size_squares)
        cube_size = cube_size_squares * square_size
        center_cube = translate_cube_vertices(base_cube, 
                                           center_x - cube_size/2, 
                                           center_y - cube_size/2)
        output = draw_cube(output, K, R, tvec, center_cube)
    
    # Optionally draw coordinate axes
    if draw_axis:
        axis_points = create_axis_points(square_size, axis_length_squares=1.5)
        output = draw_axes(output, K, R, tvec, axis_points)
    
    # Display pose information
    # Translation gives distance from camera to checkerboard origin
    distance = np.linalg.norm(tvec)
    cv2.putText(output, f"Distance: {distance:.0f}mm", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    return output, True


def run_webcam(K, dist_coeffs, pattern_size, square_size, camera_id=0,
               mesh_vertices=None, mesh_faces=None, flip_axes=""):
    """
    Run AR demo with webcam input.
    
    Args:
        K: Camera intrinsic matrix
        dist_coeffs: Distortion coefficients
        pattern_size: Checkerboard pattern size
        square_size: Square size in mm
        camera_id: Webcam device ID
        mesh_vertices: Optional mesh vertices (if None, uses cube)
        mesh_faces: Optional mesh faces (if None, uses cube)
        flip_axes: String specifying which axes to flip (e.g., "x", "xy", "xyz")
    """
    cap = cv2.VideoCapture(camera_id)
    
    if not cap.isOpened():
        print(f"Error: Could not open webcam {camera_id}")
        return
    
    print("\nAR Cube Demo - Webcam Mode")
    print("Controls:")
    print("  'q' - Quit")
    print("  'c' - Toggle corner display")
    print("  'a' - Toggle axes display")
    print("-" * 30)
    
    draw_corners = True
    draw_axis = True
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame")
            break
        
        # Process the frame
        output, detected = process_frame(
            frame, K, dist_coeffs, pattern_size, square_size,
            cube_size_squares=2, draw_corners=draw_corners, draw_axis=draw_axis,
            mesh_vertices=mesh_vertices, mesh_faces=mesh_faces, flip_axes=flip_axes
        )
        
        # Show instructions
        cv2.putText(output, "Press 'q' to quit", (10, output.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128, 128, 128), 1)
        
        cv2.imshow('AR Cube Demo', output)
        
        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            draw_corners = not draw_corners
            print(f"Corner display: {'ON' if draw_corners else 'OFF'}")
        elif key == ord('a'):
            draw_axis = not draw_axis
            print(f"Axes display: {'ON' if draw_axis else 'OFF'}")
    
    cap.release()
    cv2.destroyAllWindows()


def run_image(K, dist_coeffs, pattern_size, square_size, image_path,
              mesh_vertices=None, mesh_faces=None, flip_axes="", output_path=None):
    """
    Run AR demo on a single image.
    
    Args:
        K: Camera intrinsic matrix
        dist_coeffs: Distortion coefficients
        pattern_size: Checkerboard pattern size
        square_size: Square size in mm
        image_path: Path to input image
        mesh_vertices: Optional mesh vertices (if None, uses cube)
        mesh_faces: Optional mesh faces (if None, uses cube)
        flip_axes: String specifying which axes to flip (e.g., "x", "xy", "xyz")
        output_path: Optional path for output image (if None, auto-generates from input path)
    """
    if not os.path.exists(image_path):
        print(f"Error: Image file '{image_path}' not found")
        return
    
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not read image '{image_path}'")
        return
    
    print(f"\nProcessing image: {image_path}")
    print(f"Image size: {img.shape[1]} x {img.shape[0]}")
    
    # Process the image
    output, detected = process_frame(
        img, K, dist_coeffs, pattern_size, square_size,
        cube_size_squares=2, draw_corners=False, draw_axis=True,
        mesh_vertices=mesh_vertices, mesh_faces=mesh_faces, flip_axes=flip_axes
    )
    
    if detected:
        print("Checkerboard detected - cube rendered!")
    else:
        print("No checkerboard found in image")
    
    # Show result
    print("\nPress any key to close...")
    cv2.imshow('AR Cube Demo', output)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    # Save output
    if output_path is None:
        # Auto-generate output path if not specified
        output_path = os.path.splitext(image_path)[0] + '-output.jpg'
    else:
        # Ensure output directory exists
        output_dir = os.path.dirname(output_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
    
    cv2.imwrite(output_path, output)
    print(f"Output saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='AR Cube Demo - Overlay 3D cube on checkerboard',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # With webcam (camera 0) - default cube
  python ar_cube_demo.py --calibration_file camera_calibration.yaml --input 0 --pattern_size 9x6 --square_size 25.0
  
  # With image file - default cube
  python ar_cube_demo.py --calibration_file camera_calibration.yaml --input test.jpg --pattern_size 9x6 --square_size 25.0
  
  # With custom OBJ file
  python ar_cube_demo.py --calibration_file camera_calibration.yaml --input test.jpg --pattern_size 9x6 --square_size 25.0 --obj_file model.obj
  
  # With OBJ file and axis flipping (for incorrectly oriented models)
  python ar_cube_demo.py --calibration_file camera_calibration.yaml --input test.jpg --pattern_size 9x6 --square_size 25.0 --obj_file model.obj --flip_axes xy

The 3D object will appear to "sit" on top of the detected checkerboard.
By default, a solid purple cube is rendered. Use --obj_file to load a custom OBJ model.
Use --flip_axes to correct model orientation (e.g., "x", "xy", "xyz").
Coordinate axes: X=Red, Y=Green, Z=Blue
        """
    )
    
    parser.add_argument(
        '--calibration_file',
        type=str,
        required=True,
        help='Path to camera calibration YAML file'
    )
    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='Input source: "0" for webcam, or path to image file'
    )
    parser.add_argument(
        '--pattern_size',
        type=str,
        required=True,
        help='Number of inner corners (e.g., "9x6")'
    )
    parser.add_argument(
        '--square_size',
        type=float,
        required=True,
        help='Physical size of each checkerboard square in mm'
    )
    parser.add_argument(
        '--cube_size',
        type=int,
        default=2,
        help='Size of cube in squares (default: 2)'
    )
    parser.add_argument(
        '--obj_file',
        type=str,
        default=None,
        help='Optional path to OBJ file to render instead of cube'
    )
    parser.add_argument(
        '--flip_axes',
        type=str,
        default='',
        help='Flip OBJ model along specified axes (e.g., "x", "xy", "xyz"). Valid: x, y, z in any combination'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output path for processed image (image mode only). If not specified, auto-generates from input filename'
    )
    
    args = parser.parse_args()
    
    # Parse pattern size
    try:
        pattern_size = parse_pattern_size(args.pattern_size)
    except ValueError as e:
        print(f"Error: {e}")
        return 1
    
    # Load calibration
    result = load_calibration(args.calibration_file)
    if result is None:
        return 1
    
    K, dist_coeffs = result
    
    # Load OBJ file if provided
    mesh_vertices = None
    mesh_faces = None
    if args.obj_file:
        try:
            print(f"\nLoading OBJ file: {args.obj_file}")
            mesh_vertices, mesh_faces = load_obj_file(args.obj_file)
            print(f"  Loaded {len(mesh_vertices)} vertices, {len(mesh_faces)} faces")
        except Exception as e:
            print(f"Error loading OBJ file: {e}")
            return 1
    
    print(f"\nPattern size: {pattern_size[0]}x{pattern_size[1]} inner corners")
    print(f"Square size: {args.square_size}mm")
    if mesh_vertices is not None:
        print(f"Rendering OBJ mesh: {args.obj_file}")
        if args.flip_axes:
            print(f"Flipping axes: {args.flip_axes}")
    else:
        print(f"Cube size: {args.cube_size} squares")
    
    # Run appropriate mode
    if args.input == '0' or args.input.isdigit():
        # Webcam mode
        camera_id = int(args.input)
        run_webcam(K, dist_coeffs, pattern_size, args.square_size, camera_id,
                  mesh_vertices=mesh_vertices, mesh_faces=mesh_faces, flip_axes=args.flip_axes)
    else:
        # Image mode
        run_image(K, dist_coeffs, pattern_size, args.square_size, args.input,
                 mesh_vertices=mesh_vertices, mesh_faces=mesh_faces, flip_axes=args.flip_axes,
                 output_path=args.output)
    
    return 0


if __name__ == "__main__":
    exit(main())

