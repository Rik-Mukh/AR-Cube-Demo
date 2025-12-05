"""
Utility functions for AR Cube Demo.
Contains core computer vision math for 3D projection and geometry helpers.
"""

import numpy as np


def project_point(K, R, t, point_3d):
    """
    Manually project a 3D point to 2D image coordinates.
    
    This implements the full camera projection model:
        X_cam = R @ X_world + t      (transform to camera coordinates)
        x_homogeneous = K @ X_cam    (apply intrinsic matrix)
        x_pixel = x_homogeneous[:2] / x_homogeneous[2]  (perspective divide)
    
    Args:
        K: 3x3 camera intrinsic matrix (contains focal length, principal point)
        R: 3x3 rotation matrix (camera extrinsics - orientation)
        t: 3x1 translation vector (camera extrinsics - position)
        point_3d: (3,) array of 3D world coordinates [X, Y, Z]
    
    Returns:
        (x, y) tuple of pixel coordinates
    """
    # Ensure point_3d is a column vector
    point_3d = np.array(point_3d).reshape(3, 1)
    t = np.array(t).reshape(3, 1)
    
    # Transform from world coordinates to camera coordinates
    # X_cam = R @ X_world + t
    X_cam = R @ point_3d + t
    
    # Apply intrinsic matrix to get homogeneous image coordinates
    # x_homogeneous = K @ X_cam
    x_homogeneous = K @ X_cam
    
    # Perspective division: convert from homogeneous to Cartesian
    # This is the key step that creates perspective projection
    x = x_homogeneous[0, 0] / x_homogeneous[2, 0]
    y = x_homogeneous[1, 0] / x_homogeneous[2, 0]
    
    return (x, y)


def project_points(K, R, t, points_3d):
    """
    Project multiple 3D points to 2D image coordinates.
    
    Args:
        K: 3x3 camera intrinsic matrix
        R: 3x3 rotation matrix
        t: 3x1 translation vector
        points_3d: Nx3 array of 3D world coordinates
    
    Returns:
        Nx2 array of pixel coordinates
    """
    points_2d = []
    for point in points_3d:
        x, y = project_point(K, R, t, point)
        points_2d.append([x, y])
    return np.array(points_2d)


def create_cube_vertices(square_size, cube_size_squares=2):
    """
    Define the 8 vertices of a cube in the checkerboard coordinate system.
    
    The cube is positioned with:
    - Base sitting on the checkerboard (z=0 plane)
    - Origin at the first corner of the checkerboard
    - X and Y axes aligned with the checkerboard grid
    - Z axis pointing up (out of the board)
    
    Vertex ordering:
        4----5      Top face (z = height)
       /|   /|
      7----6 |
      | 0--|-1      Base face (z = 0)
      |/   |/
      3----2
    
    Args:
        square_size: Size of one checkerboard square (in mm or consistent units)
        cube_size_squares: Size of the cube in number of squares (default: 2)
    
    Returns:
        8x3 numpy array of vertex coordinates
    """
    size = cube_size_squares * square_size
    
    # Define 8 vertices: 4 on base (z=0), 4 on top (z=size)
    vertices = np.array([
        [0, 0, 0],           # 0: Base front-left
        [size, 0, 0],        # 1: Base front-right
        [size, size, 0],     # 2: Base back-right
        [0, size, 0],        # 3: Base back-left
        [0, 0, -size],       # 4: Top front-left (negative Z = up in OpenCV convention)
        [size, 0, -size],    # 5: Top front-right
        [size, size, -size], # 6: Top back-right
        [0, size, -size],    # 7: Top back-left
    ], dtype=np.float32)
    
    return vertices


def get_cube_edges():
    """
    Define which vertices to connect to draw the cube edges.
    
    Returns a list of (start_vertex_idx, end_vertex_idx, edge_type) tuples.
    Edge types: 'base', 'top', 'vertical' for color coding.
    
    Returns:
        List of (v1, v2, type) tuples defining edges
    """
    edges = [
        # Base edges (z=0 plane)
        (0, 1, 'base'),
        (1, 2, 'base'),
        (2, 3, 'base'),
        (3, 0, 'base'),
        # Top edges (z=size plane)
        (4, 5, 'top'),
        (5, 6, 'top'),
        (6, 7, 'top'),
        (7, 4, 'top'),
        # Vertical edges (connecting base to top)
        (0, 4, 'vertical'),
        (1, 5, 'vertical'),
        (2, 6, 'vertical'),
        (3, 7, 'vertical'),
    ]
    return edges


def get_edge_color(edge_type):
    """
    Get BGR color for an edge type.
    
    Args:
        edge_type: 'base', 'top', or 'vertical'
    
    Returns:
        (B, G, R) color tuple
    """
    colors = {
        'base': (0, 255, 0),      # Green for base
        'top': (255, 0, 0),       # Blue for top
        'vertical': (0, 0, 255),  # Red for vertical edges
    }
    return colors.get(edge_type, (255, 255, 255))


def create_object_points(pattern_size, square_size):
    """
    Generate 3D object points for checkerboard corners.
    
    The checkerboard is assumed to lie on the z=0 plane, with corners
    arranged in a grid pattern. This matches OpenCV's convention.
    
    Args:
        pattern_size: Tuple (cols, rows) of inner corners (e.g., (9, 6))
        square_size: Physical size of each square in mm (or consistent units)
    
    Returns:
        Nx3 numpy array of 3D points, where N = cols * rows
    """
    cols, rows = pattern_size
    
    # Create grid of points on z=0 plane
    # OpenCV expects points in row-major order
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp *= square_size
    
    return objp


def create_axis_points(square_size, axis_length_squares=3):
    """
    Create 3D points for drawing coordinate axes.
    
    Args:
        square_size: Size of one checkerboard square
        axis_length_squares: Length of axes in number of squares
    
    Returns:
        4x3 array: origin, X-axis end, Y-axis end, Z-axis end
    """
    length = axis_length_squares * square_size
    
    axis_points = np.array([
        [0, 0, 0],          # Origin
        [length, 0, 0],     # X-axis (red)
        [0, length, 0],     # Y-axis (green)
        [0, 0, -length],    # Z-axis (blue) - negative because Z points up
    ], dtype=np.float32)
    
    return axis_points


def parse_pattern_size(pattern_str):
    """
    Parse pattern size string like "9x6" into tuple (9, 6).
    
    Args:
        pattern_str: String in format "WIDTHxHEIGHT" (e.g., "9x6")
    
    Returns:
        Tuple (width, height) of integers
    
    Raises:
        ValueError: If string format is invalid
    """
    try:
        parts = pattern_str.lower().split('x')
        if len(parts) != 2:
            raise ValueError
        return (int(parts[0]), int(parts[1]))
    except (ValueError, AttributeError):
        raise ValueError(f"Invalid pattern size format: '{pattern_str}'. Expected format: 'WIDTHxHEIGHT' (e.g., '9x6')")

