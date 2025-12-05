#!/usr/bin/env python3
"""
Camera Calibration Script for AR Cube Demo.

This script calibrates a camera using multiple images of a checkerboard pattern.
It computes the camera intrinsic matrix (K) and distortion coefficients, which
are essential for accurate 3D-to-2D projection in augmented reality applications.

Usage:
    python calibrate_camera.py \
        --images_dir ./calibration_images \
        --pattern_size 9x7 \
        --square_size 30.0

The calibration process:
1. Detect checkerboard corners in each image
2. Refine corner positions to sub-pixel accuracy
3. Use all detected corners to solve for camera parameters
4. Save results to YAML file for use in AR demo
"""

import cv2
import numpy as np
import glob
import yaml
import argparse
import os
from utils import create_object_points, parse_pattern_size


def calibrate_camera(images_dir, pattern_size, square_size, show_corners=False, debug=False):
    """
    Calibrate camera using checkerboard images.
    
    Args:
        images_dir: Directory containing calibration images
        pattern_size: Tuple (cols, rows) of inner corners
        square_size: Physical size of each square in mm
        show_corners: If True, display detected corners
    
    Returns:
        Tuple (camera_matrix, dist_coeffs, image_size, reprojection_error)
        or None if calibration fails
    """
    # Prepare object points (3D points in checkerboard coordinate system)
    # These are the same for all images since we use a planar checkerboard
    objp = create_object_points(pattern_size, square_size)
    
    # Arrays to store object points and image points from all images
    obj_points = []  # 3D points in world coordinate system
    img_points = []  # 2D points in image plane
    
    # Find all images in the directory
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(images_dir, ext)))
        image_files.extend(glob.glob(os.path.join(images_dir, ext.upper())))
    
    if not image_files:
        print(f"Error: No images found in '{images_dir}'")
        return None
    
    print(f"Found {len(image_files)} images in '{images_dir}'")
    print(f"Looking for {pattern_size[0]}x{pattern_size[1]} inner corners...")
    print("-" * 50)
    
    image_size = None
    successful_detections = 0
    
    # Process each image
    for img_path in sorted(image_files):
        img = cv2.imread(img_path)
        if img is None:
            print(f"  Warning: Could not read '{os.path.basename(img_path)}'")
            continue
        
        # Convert to grayscale for corner detection
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Store image size (needed for calibration)
        if image_size is None:
            image_size = gray.shape[::-1]  # (width, height)
        
        # Find checkerboard corners
        # cv2.findChessboardCorners returns (success, corners)
        # corners is an Nx1x2 array of 2D points
        # Try with multiple flag combinations for better detection
        flags = (cv2.CALIB_CB_ADAPTIVE_THRESH + 
                 cv2.CALIB_CB_NORMALIZE_IMAGE + 
                 cv2.CALIB_CB_FAST_CHECK)
        
        ret, corners = cv2.findChessboardCorners(gray, pattern_size, flags)
        
        # If that fails, try with additional flags
        if not ret:
            flags = (cv2.CALIB_CB_ADAPTIVE_THRESH + 
                     cv2.CALIB_CB_NORMALIZE_IMAGE + 
                     cv2.CALIB_CB_FILTER_QUADS)
            ret, corners = cv2.findChessboardCorners(gray, pattern_size, flags)
        
        # If still failing, try with just basic flags
        if not ret:
            ret, corners = cv2.findChessboardCorners(gray, pattern_size, 0)
        
        if ret:
            # Refine corner positions to sub-pixel accuracy
            # This is crucial for accurate calibration!
            # cornerSubPix uses local image gradients to find precise corner locations
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corners_refined = cv2.cornerSubPix(
                gray, corners, (11, 11), (-1, -1), criteria
            )
            
            # Store the points
            obj_points.append(objp)
            img_points.append(corners_refined)
            successful_detections += 1
            print(f"  [OK] {os.path.basename(img_path)}")
            
            # Optionally show detected corners
            if show_corners:
                img_with_corners = img.copy()
                cv2.drawChessboardCorners(img_with_corners, pattern_size, corners_refined, ret)
                cv2.imshow('Detected Corners', img_with_corners)
                cv2.waitKey(500)  # Show for 500ms
        else:
            print(f"  [FAIL] {os.path.basename(img_path)} - corners not found")
            if debug:
                # Save debug image with threshold visualization
                debug_img = cv2.adaptiveThreshold(
                    gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                    cv2.THRESH_BINARY, 11, 2
                )
                debug_path = os.path.join(images_dir, f"debug_{os.path.basename(img_path)}")
                cv2.imwrite(debug_path, debug_img)
                print(f"         Debug image saved: {debug_path}")
    
    if show_corners:
        cv2.destroyAllWindows()
    
    print("-" * 50)
    print(f"Successfully detected corners in {successful_detections}/{len(image_files)} images")
    
    if successful_detections < 3:
        print("\nError: Need at least 3 images with detected corners for calibration")
        print("\nTroubleshooting tips:")
        print("  1. Verify pattern_size matches your checkerboard:")
        print("     - Count the INNER corners (not squares, but corner intersections)")
        print("     - Example: A board with 10x8 squares has 9x7 inner corners")
        print("  2. Check image quality:")
        print("     - Images should be sharp and in focus")
        print("     - Good lighting with clear contrast between squares")
        print("     - Checkerboard should be fully visible in frame")
        print("  3. Try different pattern sizes:")
        print("     - Common sizes: 9x6, 8x6, 7x5, 6x4")
        print("  4. Use --debug flag to save thresholded images for inspection")
        print("  5. Use --show_corners to visualize detection attempts")
        return None
    
    # Perform camera calibration
    # cv2.calibrateCamera solves for:
    # - camera_matrix (K): 3x3 intrinsic matrix containing focal lengths and principal point
    # - dist_coeffs: distortion coefficients (radial and tangential)
    # - rvecs: rotation vectors for each image
    # - tvecs: translation vectors for each image
    print("\nCalibrating camera...")
    
    ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        obj_points,
        img_points,
        image_size,
        None,  # Initial camera matrix (None = estimate)
        None,  # Initial distortion coefficients (None = estimate)
        flags=cv2.CALIB_FIX_K3  # Fix k3 to reduce overfitting
    )
    
    # Calculate reprojection error
    # This measures how well the calibration fits the data
    # Lower is better; typically < 0.5 pixels is good
    total_error = 0
    for i in range(len(obj_points)):
        # Project 3D points to 2D using estimated parameters
        img_points_reprojected, _ = cv2.projectPoints(
            obj_points[i], rvecs[i], tvecs[i], camera_matrix, dist_coeffs
        )
        # Calculate error as Euclidean distance
        error = cv2.norm(img_points[i], img_points_reprojected, cv2.NORM_L2) / len(img_points_reprojected)
        total_error += error
    
    mean_error = total_error / len(obj_points)
    
    return camera_matrix, dist_coeffs, image_size, mean_error


def save_calibration(filepath, camera_matrix, dist_coeffs, image_size):
    """
    Save calibration results to YAML file.
    
    Args:
        filepath: Output file path
        camera_matrix: 3x3 camera intrinsic matrix
        dist_coeffs: Distortion coefficients
        image_size: Image (width, height)
    """
    # Convert numpy arrays to lists for YAML serialization
    calibration_data = {
        'camera_matrix': camera_matrix.tolist(),
        'dist_coeffs': dist_coeffs.flatten().tolist(),
        'image_width': image_size[0],
        'image_height': image_size[1],
    }
    
    with open(filepath, 'w') as f:
        yaml.dump(calibration_data, f, default_flow_style=False)
    
    print(f"\nCalibration saved to '{filepath}'")


def print_calibration_results(camera_matrix, dist_coeffs, image_size, reprojection_error):
    """
    Print calibration results in a readable format.
    """
    print("\n" + "=" * 50)
    print("CALIBRATION RESULTS")
    print("=" * 50)
    
    print(f"\nImage size: {image_size[0]} x {image_size[1]} pixels")
    
    print("\nCamera Matrix (K):")
    print("  | fx   0   cx |")
    print("  |  0  fy   cy |")
    print("  |  0   0    1 |")
    print(f"\n  fx (focal length x): {camera_matrix[0, 0]:.2f} pixels")
    print(f"  fy (focal length y): {camera_matrix[1, 1]:.2f} pixels")
    print(f"  cx (principal point x): {camera_matrix[0, 2]:.2f} pixels")
    print(f"  cy (principal point y): {camera_matrix[1, 2]:.2f} pixels")
    
    print("\nDistortion Coefficients:")
    print(f"  k1: {dist_coeffs[0, 0]:.6f} (radial)")
    print(f"  k2: {dist_coeffs[0, 1]:.6f} (radial)")
    print(f"  p1: {dist_coeffs[0, 2]:.6f} (tangential)")
    print(f"  p2: {dist_coeffs[0, 3]:.6f} (tangential)")
    if len(dist_coeffs[0]) > 4:
        print(f"  k3: {dist_coeffs[0, 4]:.6f} (radial)")
    
    print(f"\nReprojection Error: {reprojection_error:.4f} pixels")
    if reprojection_error < 0.5:
        print("  (Excellent - error < 0.5 pixels)")
    elif reprojection_error < 1.0:
        print("  (Good - error < 1.0 pixels)")
    else:
        print("  (Consider recalibrating with better images)")
    
    print("=" * 50)


def main():
    parser = argparse.ArgumentParser(
        description='Calibrate camera using checkerboard images',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python calibrate_camera.py --images_dir ./calibration_images --pattern_size 9x6 --square_size 25.0
  python calibrate_camera.py --images_dir ./photos --pattern_size 7x5 --square_size 30.0 --show_corners
        """
    )
    
    parser.add_argument(
        '--images_dir',
        type=str,
        required=True,
        help='Directory containing checkerboard calibration images'
    )
    parser.add_argument(
        '--pattern_size',
        type=str,
        required=True,
        help='Number of inner corners (e.g., "9x6" means 9 columns, 6 rows)'
    )
    parser.add_argument(
        '--square_size',
        type=float,
        required=True,
        help='Physical size of each checkerboard square in mm'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='camera_calibration.yaml',
        help='Output calibration file (default: camera_calibration.yaml)'
    )
    parser.add_argument(
        '--show_corners',
        action='store_true',
        help='Display detected corners for each image'
    )
    parser.add_argument(
        '--debug',
        action='store_true',
        help='Save debug images showing detection attempts'
    )
    
    args = parser.parse_args()
    
    # Parse pattern size string
    try:
        pattern_size = parse_pattern_size(args.pattern_size)
    except ValueError as e:
        print(f"Error: {e}")
        return 1
    
    # Validate images directory
    if not os.path.isdir(args.images_dir):
        print(f"Error: '{args.images_dir}' is not a valid directory")
        return 1
    
    # Run calibration
    result = calibrate_camera(
        args.images_dir,
        pattern_size,
        args.square_size,
        show_corners=args.show_corners,
        debug=args.debug
    )
    
    if result is None:
        print("\nCalibration failed!")
        return 1
    
    camera_matrix, dist_coeffs, image_size, reprojection_error = result
    
    # Print results
    print_calibration_results(camera_matrix, dist_coeffs, image_size, reprojection_error)
    
    # Save calibration
    save_calibration(args.output, camera_matrix, dist_coeffs, image_size)
    
    return 0


if __name__ == "__main__":
    exit(main())

