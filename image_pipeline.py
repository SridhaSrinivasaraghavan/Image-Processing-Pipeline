# ----------------------------------------------------------------------------
# Advanced Multi-Scale Feature Detection Toolkit
#
# A single-file Python script to build and compare a custom image processing
# pipeline using NumPy against optimized OpenCV functions.
#
# Pipeline Stages:
# 1. Edge Detection (Sobel)
# 2. Feature Enhancement (Sharpening)
# 3. Corner Detection (Harris)
# ----------------------------------------------------------------------------

import numpy as np
import cv2
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------
# PART 1: "FROM SCRATCH" CORE FUNCTIONS 🧠
# ----------------------------------------------------------------------------

def convolve2d(image, kernel):
    """A simple 2D convolution implementation from scratch."""
    k_h, k_w = kernel.shape
    h, w = image.shape
    
    pad_h, pad_w = k_h // 2, k_w // 2
    
    padded_image = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant')
    output = np.zeros_like(image, dtype=np.float64)

    for y in range(h):
        for x in range(w):
            roi = padded_image[y:y + k_h, x:x + k_w]
            output[y, x] = np.sum(roi * kernel)
            
    return output

def scratch_sobel_edges(image):
    """Detects edges using the Sobel operator implemented from scratch."""
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])
    
    grad_x = convolve2d(image, sobel_x)
    grad_y = convolve2d(image, sobel_y)
    
    magnitude = np.sqrt(grad_x**2 + grad_y**2)
    magnitude = (magnitude / np.max(magnitude) * 255).astype(np.uint8)
    return magnitude

def scratch_sharpen(image):
    """Sharpens an image using a standard sharpening kernel from scratch."""
    sharpen_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    
    sharpened = convolve2d(image, sharpen_kernel)
    sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)
    return sharpened

def scratch_harris_corners(image, k=0.04, window_size=3, threshold=0.01):
    """Detects corners using the Harris algorithm implemented from scratch."""
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])
    
    ix = convolve2d(image, sobel_x)
    iy = convolve2d(image, sobel_y)
    
    ix2 = ix**2
    iy2 = iy**2
    ixy = ix * iy
    
    window = np.ones((window_size, window_size))
    sum_ix2 = convolve2d(ix2, window)
    sum_iy2 = convolve2d(iy2, window)
    sum_ixy = convolve2d(ixy, window)
    
    det_m = (sum_ix2 * sum_iy2) - (sum_ixy**2)
    trace_m = sum_ix2 + sum_iy2
    harris_response = det_m - k * (trace_m**2)
    
    corners = harris_response > (harris_response.max() * threshold)
    return corners

# ----------------------------------------------------------------------------
# PART 2: MAIN EXECUTION SCRIPT
# ----------------------------------------------------------------------------

if __name__ == "__main__":
    print("--- Starting Image Processing Pipeline ---")

    try:
        image = cv2.imread('test_image.jpg', cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError
        print("Successfully loaded 'test_image.jpg'.")
    except FileNotFoundError:
        print("'test_image.jpg' not found. Creating a synthetic checkerboard image for demonstration.")
        ix, iy = np.meshgrid(range(200), range(200))
        image = (ix // 20 % 2 == iy // 20 % 2) * 255
        image = image.astype(np.uint8)
    
    # --- FIX IS HERE ---
    # Convert image to float32 for compatibility with OpenCV functions like cornerHarris
    image_float = image.astype(np.float32)

    print("\nStep 1: Running the 'From Scratch' NumPy pipeline (this may take a moment)...")
    scratch_edges = scratch_sobel_edges(image_float)
    scratch_sharpened = scratch_sharpen(image_float)
    corner_map = scratch_harris_corners(image_float)
    scratch_corners_img = image.copy()
    scratch_corners_img[corner_map] = 255
    print("... 'From Scratch' pipeline complete.")

    print("\nStep 2: Running the optimized OpenCV pipeline...")
    # Edge Detection
    cv_sobel_x = cv2.Sobel(image_float, cv2.CV_32F, 1, 0, ksize=3)
    cv_sobel_y = cv2.Sobel(image_float, cv2.CV_32F, 0, 1, ksize=3)
    cv_edges = cv2.magnitude(cv_sobel_x, cv_sobel_y)
    cv_edges = cv2.normalize(cv_edges, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # Sharpening
    sharpen_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    cv_sharpened = cv2.filter2D(image, -1, sharpen_kernel)

    # Corner Detection
    harris_response_cv = cv2.cornerHarris(image_float, 2, 3, 0.04)
    harris_response_cv = cv2.dilate(harris_response_cv, None)
    cv_corners_img = image.copy()
    cv_corners_img[harris_response_cv > 0.01 * harris_response_cv.max()] = 255
    print("... OpenCV pipeline complete.")
    
    print("\nStep 3: Generating comparison plot...")
    fig, axes = plt.subplots(3, 3, figsize=(15, 15))
    plt.style.use('grayscale')

    titles = [
        'Original Image', 'Scratch Sobel Edges', 'OpenCV Sobel Edges',
        'Original Image', 'Scratch Sharpened', 'OpenCV Sharpened',
        'Original Image', 'Scratch Harris Corners', 'OpenCV Harris Corners'
    ]
    images = [
        image, scratch_edges, cv_edges,
        image, scratch_sharpened, cv_sharpened,
        image, scratch_corners_img, cv_corners_img
    ]

    for i, ax in enumerate(axes.flat):
        ax.imshow(images[i])
        ax.set_title(titles[i], fontsize=14)
        ax.axis('off')
    
    fig.suptitle('From-Scratch NumPy vs. Optimized OpenCV Pipeline', fontsize=20, y=0.93)
    plt.tight_layout(rect=[0, 0, 1, 0.9])
    plt.show()
    
    print("\n--- Pipeline Finished ---")