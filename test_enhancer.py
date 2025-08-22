#!/usr/bin/env python3
"""
Test script for the star photo enhancer
Creates a synthetic star field image for testing without requiring actual CR2 files
"""

import numpy as np
import cv2
from star_enhancer import StarPhotoEnhancer
import os


def create_synthetic_star_image(width=1920, height=1280):
    """Create a synthetic star field image for testing"""
    print("Creating synthetic star field image...")
    
    # Create dark background with slight gradient (simulating sky glow)
    image = np.zeros((height, width, 3), dtype=np.uint16)
    
    # Add gradient for sky glow
    for y in range(height):
        gradient_value = int(1000 * (1 - y / height))  # Darker at top
        image[y, :] = gradient_value
    
    # Add noise (atmospheric effects)
    noise = np.random.normal(0, 500, (height, width, 3))
    image = image + noise
    
    # Add stars of various sizes and intensities
    num_bright_stars = 50
    num_medium_stars = 200
    num_faint_stars = 500
    
    # Bright stars
    for _ in range(num_bright_stars):
        x, y = np.random.randint(10, width-10), np.random.randint(10, height-10)
        intensity = np.random.randint(40000, 65535)
        size = np.random.randint(2, 4)
        cv2.circle(image, (x, y), size, (intensity, intensity, intensity), -1)
        # Add slight color variation
        color_shift = np.random.uniform(0.8, 1.2, 3)
        image[y-size:y+size+1, x-size:x+size+1] *= color_shift
    
    # Medium stars
    for _ in range(num_medium_stars):
        x, y = np.random.randint(5, width-5), np.random.randint(5, height-5)
        intensity = np.random.randint(20000, 40000)
        cv2.circle(image, (x, y), 1, (intensity, intensity, intensity), -1)
    
    # Faint stars
    for _ in range(num_faint_stars):
        x, y = np.random.randint(0, width), np.random.randint(0, height)
        intensity = np.random.randint(8000, 20000)
        image[y, x] = [intensity, intensity, intensity]
    
    # Add some nebula-like regions
    for _ in range(3):
        cx, cy = np.random.randint(100, width-100), np.random.randint(100, height-100)
        radius = np.random.randint(50, 150)
        color = np.random.uniform(0.5, 1.5, 3) * 5000
        
        y, x = np.ogrid[:height, :width]
        mask = (x - cx)**2 + (y - cy)**2 <= radius**2
        nebula_intensity = np.exp(-((x - cx)**2 + (y - cy)**2) / (2 * radius**2))
        
        for c in range(3):
            image[:, :, c] += nebula_intensity * color[c]
    
    # Ensure valid range
    image = np.clip(image, 0, 65535).astype(np.uint16)
    
    return image


def test_enhancement_pipeline():
    """Test the enhancement pipeline with a synthetic image"""
    print("Testing Star Photo Enhancer\n")
    print("="*50)
    
    # Create test image
    test_image = create_synthetic_star_image()
    
    # Save test image as TIFF (16-bit)
    test_input_path = "test_star_field.tiff"
    cv2.imwrite(test_input_path, cv2.cvtColor(test_image, cv2.COLOR_RGB2BGR))
    print(f"Saved test image: {test_input_path}")
    
    # Create enhancer (will use fallback analysis without API key)
    enhancer = StarPhotoEnhancer()
    
    # Test the analysis
    print("\nTesting image analysis...")
    plan = enhancer.analyze_image_with_llm(test_image)
    print(f"Enhancement plan generated with {len(plan.steps)} steps")
    
    # Test enhancement
    print("\nTesting image enhancement...")
    enhanced = enhancer.enhance_image(test_image, plan)
    print("Enhancement complete")
    
    # Save enhanced image
    output_path = "test_star_field_enhanced.jpg"
    enhancer.save_enhanced_image(enhanced, output_path)
    
    # Create comparison image
    print("\nCreating before/after comparison...")
    original_8bit = (test_image / 256).astype('uint8')
    enhanced_8bit = (enhanced / 256).astype('uint8')
    
    # Stack images side by side
    comparison = np.hstack([original_8bit, enhanced_8bit])
    
    # Add labels
    cv2.putText(comparison, "Original", (50, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
    cv2.putText(comparison, "Enhanced", (original_8bit.shape[1] + 50, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
    
    comparison_path = "test_comparison.jpg"
    cv2.imwrite(comparison_path, cv2.cvtColor(comparison, cv2.COLOR_RGB2BGR))
    print(f"Saved comparison: {comparison_path}")
    
    print("\n" + "="*50)
    print("Test complete! Check the output files:")
    print(f"  - Original: {test_input_path}")
    print(f"  - Enhanced: {output_path}")
    print(f"  - Comparison: {comparison_path}")
    
    # Clean up test files (optional)
    cleanup = input("\nDelete test files? (y/n): ").lower() == 'y'
    if cleanup:
        for file in [test_input_path, output_path, comparison_path, 
                    "test_star_field_enhanced_16bit.tiff"]:
            if os.path.exists(file):
                os.remove(file)
                print(f"Deleted: {file}")


if __name__ == "__main__":
    test_enhancement_pipeline()