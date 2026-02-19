# Run calibration from existing images (no camera capture).
# Usage: python3 scripts/rgb/calibrate_from_images.py
# Run from cams_calibration/ or repo root.
# Expects images in images_calib_cam_1/color/*.png and images_calib_cam_2/color/*.png

import os
import glob

# Get the absolute path to the current file
script_path = os.path.abspath(__file__)
repo_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from utils.settings import Settings
settings = Settings()

import cv2
import numpy as np
from utils.calib_utils import (
    calibrate_camera,
    save_cam_params,
    load_cam_params,
    stereo_calibrate,
    save_cam_to_cam_params,
)

# Define paths (same as calibrate_cameras.py)
c1_color_imgs_dir = os.path.join(repo_path, "images_calib_cam_1", "color")
c2_color_imgs_dir = os.path.join(repo_path, "images_calib_cam_2", "color")
c1_color_params_path = os.path.join(repo_path, "config", "cam_params", "c1_params_color.yaml")
c2_color_params_path = os.path.join(repo_path, "config", "cam_params", "c2_params_color.yaml")
c1_to_c2_color_params_path = os.path.join(repo_path, "config", "cam_params", "c1_to_c2_params_color.yaml")

# Ensure output directories exist
os.makedirs(os.path.dirname(c1_color_params_path), exist_ok=True)

# Debug prints (paths + image counts)
np.set_printoptions(precision=6, suppress=True)
print("=== Calibrate from images ===")
print("repo_path:", repo_path)
print("cam1 images glob:", os.path.join(c1_color_imgs_dir, "*.png"))
print("cam2 images glob:", os.path.join(c2_color_imgs_dir, "*.png"))
cam1_imgs = sorted(glob.glob(os.path.join(c1_color_imgs_dir, "*.png")))
cam2_imgs = sorted(glob.glob(os.path.join(c2_color_imgs_dir, "*.png")))
print(f"cam1 image count: {len(cam1_imgs)} (example: {cam1_imgs[:3]})")
print(f"cam2 image count: {len(cam2_imgs)} (example: {cam2_imgs[:3]})")
print(f"Settings checkerboard (rows, columns, square_m)=({settings.checkerboard_rows}, {settings.checkerboard_columns}, {settings.checkerboard_scaling})")
print("Outputs:")
print(" -", c1_color_params_path)
print(" -", c2_color_params_path)
print(" -", c1_to_c2_color_params_path)
print("=============================")

# Intrinsic calibration per camera
print("Calibrating camera 1...")
reproj1_color, mtx1_color, dist1_color = calibrate_camera(
    images_folder=os.path.join(c1_color_imgs_dir, "*.png")
)
save_cam_params(mtx1_color, dist1_color, reproj1_color, c1_color_params_path)
print("rmse cam1 RGB =", reproj1_color)
print("K1:\n", mtx1_color)
print("D1:\n", dist1_color)

print("Calibrating camera 2...")
reproj2_color, mtx2_color, dist2_color = calibrate_camera(
    images_folder=os.path.join(c2_color_imgs_dir, "*.png")
)
save_cam_params(mtx2_color, dist2_color, reproj2_color, c2_color_params_path)
print("rmse cam2 RGB =", reproj2_color)
print("K2:\n", mtx2_color)
print("D2:\n", dist2_color)

cv2.destroyAllWindows()

# Stereo calibration (camera 1 to camera 2)
print("Stereo calibrating...")
mtx_1_color, dist_1_color = load_cam_params(c1_color_params_path)
mtx_2_color, dist_2_color = load_cam_params(c2_color_params_path)
rmse_color, R_color, T_color = stereo_calibrate(
    mtx_1_color,
    dist_1_color,
    mtx2_color,
    dist2_color,
    os.path.join(c1_color_imgs_dir, "*.png"),
    os.path.join(c2_color_imgs_dir, "*.png"),
)
save_cam_to_cam_params(
    mtx_1_color,
    dist_1_color,
    mtx2_color,
    dist2_color,
    R_color,
    T_color,
    rmse_color,
    c1_to_c2_color_params_path,
)
cv2.destroyAllWindows()

print("Done.")
print("R (cam1->cam2):\n", R_color)
print("Computed translation RGB:")
print(T_color)
print("rmse cam to cam:", rmse_color)
