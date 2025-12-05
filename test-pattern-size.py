#!/usr/bin/env python3
"""
Diagnostic script to test different checkerboard pattern sizes.
This helps identify the correct pattern_size parameter for calibration.
"""

import cv2
import glob
import os
import argparse
import numpy as np


def test_pattern_sizes(images_dir, max_cols=12, max_rows=10):
    """
    Test various pattern sizes to find which one works.
    
    Args:
        images_dir: Directory containing calibration images
        max_cols: Maximum number of columns to test
        max_rows: Maximum number of rows to test
    """
    # Find all images
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(images_dir, ext)))
        image_files.extend(glob.glob(os.path.join(images_dir, ext.upper())))
    
    if not image_files:
        print(f"Error: No images found in '{images_dir}'")
        return
    
    print(f"Testing pattern sizes on {len(image_files)} images...")
    print("=" * 60)
    
    # Test different pattern sizes
    successful_patterns = {}
    
    for cols in range(5, max_cols + 1):
        for rows in range(4, max_rows + 1):
            pattern_size = (cols, rows)
            success_count = 0
            
            # Test on first few images
            test_images = image_files[:min(5, len(image_files))]
            
            for img_path in test_images:
                img = cv2.imread(img_path)
                if img is None:
                    continue
                
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                
                # Try detection with multiple flag combinations
                flags = (cv2.CALIB_CB_ADAPTIVE_THRESH + 
                         cv2.CALIB_CB_NORMALIZE_IMAGE + 
                         cv2.CALIB_CB_FAST_CHECK)
                
                ret, corners = cv2.findChessboardCorners(gray, pattern_size, flags)
                
                if not ret:
                    flags = (cv2.CALIB_CB_ADAPTIVE_THRESH + 
                             cv2.CALIB_CB_NORMALIZE_IMAGE + 
                             cv2.CALIB_CB_FILTER_QUADS)
                    ret, corners = cv2.findChessboardCorners(gray, pattern_size, flags)
                
                if ret:
                    success_count += 1
            
            if success_count > 0:
                success_rate = success_count / len(test_images) * 100
                successful_patterns[pattern_size] = success_rate
                print(f"  {cols}x{rows}: {success_count}/{len(test_images)} images ({success_rate:.0f}%)")
    
    print("=" * 60)
    
    if successful_patterns:
        print("\nRecommended pattern sizes (sorted by success rate):")
        sorted_patterns = sorted(successful_patterns.items(), 
                                key=lambda x: x[1], reverse=True)
        for (cols, rows), rate in sorted_patterns[:5]:
            print(f"  {cols}x{rows} - {rate:.0f}% success rate")
        print(f"\nTry using: --pattern_size {sorted_patterns[0][0][0]}x{sorted_patterns[0][0][1]}")
    else:
        print("\nNo pattern sizes detected successfully.")
        print("Possible issues:")
        print("  - Images may be too blurry or have poor contrast")
        print("  - Checkerboard may not be fully visible")
        print("  - Checkerboard may be printed on non-flat surface")
        print("  - Lighting conditions may be too poor")


def main():
    parser = argparse.ArgumentParser(
        description='Test different checkerboard pattern sizes',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        '--images_dir',
        type=str,
        required=True,
        help='Directory containing calibration images'
    )
    parser.add_argument(
        '--max_cols',
        type=int,
        default=12,
        help='Maximum number of columns to test (default: 12)'
    )
    parser.add_argument(
        '--max_rows',
        type=int,
        default=10,
        help='Maximum number of rows to test (default: 10)'
    )
    
    args = parser.parse_args()
    
    if not os.path.isdir(args.images_dir):
        print(f"Error: '{args.images_dir}' is not a valid directory")
        return 1
    
    test_pattern_sizes(args.images_dir, args.max_cols, args.max_rows)
    return 0


if __name__ == "__main__":
    exit(main())

