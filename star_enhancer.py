#!/usr/bin/env python3
"""
Star Photo Enhancer - Automatically enhances CR2 photos of stars
Uses ML/LLM to analyze and determine optimal enhancement steps
"""

import os
import sys
import argparse
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import json
import base64
from io import BytesIO

# Load environment variables
from dotenv import load_dotenv
load_dotenv()

# Image processing libraries
import rawpy
import cv2
from PIL import Image
import exifread

# ML and API libraries
import openai
from dataclasses import dataclass


@dataclass
class EnhancementPlan:
    """Data class for storing enhancement parameters"""
    brightness_adjustment: float
    contrast_adjustment: float
    noise_reduction_strength: float
    star_enhancement_strength: float
    color_balance: Dict[str, float]
    saturation_boost: float
    sharpening_amount: float
    background_reduction: float
    steps: List[str]


class StarPhotoEnhancer:
    def __init__(self, api_key: Optional[str] = None):
        """Initialize the star photo enhancer"""
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if self.api_key:
            openai.api_key = self.api_key
        
    def read_image(self, filepath: str) -> np.ndarray:
        """Read image file (CR2, PNG, JPG, TIFF, etc.) and convert to RGB array"""
        file_ext = Path(filepath).suffix.lower()
        
        if file_ext in ['.cr2', '.raw', '.nef', '.arw', '.dng']:
            # Handle RAW files
            print(f"Reading RAW file: {filepath}")
            with rawpy.imread(filepath) as raw:
                # Use default processing for initial conversion
                rgb = raw.postprocess(
                    use_camera_wb=True,
                    half_size=False,
                    no_auto_bright=False,
                    output_bps=16
                )
            return rgb
        else:
            # Handle standard image formats (PNG, JPG, TIFF, etc.)
            print(f"Reading image file: {filepath}")
            # Read with OpenCV (reads as BGR)
            img = cv2.imread(filepath, cv2.IMREAD_UNCHANGED)
            
            if img is None:
                raise ValueError(f"Could not read image file: {filepath}")
            
            # Convert BGR to RGB
            if len(img.shape) == 2:
                # Grayscale image - convert to RGB
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            else:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Convert to 16-bit if necessary
            if img.dtype == np.uint8:
                # Convert 8-bit to 16-bit
                img = (img.astype(np.float32) / 255 * 65535).astype(np.uint16)
            elif img.dtype == np.float32 or img.dtype == np.float64:
                # Assume float is in [0, 1] range
                img = (np.clip(img, 0, 1) * 65535).astype(np.uint16)
            
            return img
    
    def analyze_image_with_llm(self, image: np.ndarray) -> EnhancementPlan:
        """Use LLM to analyze the star photo and determine enhancement steps"""
        print("Analyzing image with AI...")
        
        # Normalize image properly for 8-bit conversion
        img_normalized = np.clip(image, 0, 65535)
        img_8bit = (img_normalized / 65535 * 255).astype('uint8')
        
        # Convert to PIL and create base64
        img_pil = Image.fromarray(img_8bit)
        buffered = BytesIO()
        img_pil.save(buffered, format="JPEG", quality=85)
        img_base64 = base64.b64encode(buffered.getvalue()).decode()
        
        # Calculate basic statistics for context
        stats = self._calculate_image_stats(image)
        
        if self.api_key:
            # Use OpenAI Vision API with new client format
            try:
                client = openai.OpenAI(api_key=self.api_key)
                
                response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {
                            "role": "system",
                            "content": "You are an expert astrophotography image analyzer. Analyze star photos and provide enhancement recommendations."
                        },
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": f"""Analyze this star photograph and provide enhancement parameters as JSON.
                                    Image statistics: {json.dumps(stats)}
                                    
                                    Return ONLY a JSON object with these exact fields:
                                    - brightness_adjustment: float (-0.3 to 0.3)
                                    - contrast_adjustment: float (0.9 to 1.2)
                                    - noise_reduction_strength: float (0.3 to 0.7) 
                                    - star_enhancement_strength: float (0.2 to 0.5)
                                    - color_balance: dict with "r", "g", "b" multipliers (0.95 to 1.05)
                                    - saturation_boost: float (1.0 to 1.15)
                                    - sharpening_amount: float (0 to 0.2)
                                    - background_reduction: float (0.1 to 0.3)
                                    - steps: list of enhancement step descriptions
                                    """
                                },
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/jpeg;base64,{img_base64}"
                                    }
                                }
                            ]
                        }
                    ],
                    max_tokens=500
                )
                
                content = response.choices[0].message.content
                # Extract JSON from the response
                if "```json" in content:
                    content = content.split("```json")[1].split("```")[0]
                elif "```" in content:
                    content = content.split("```")[1].split("```")[0]
                    
                result = json.loads(content.strip())
                return EnhancementPlan(**result)
                
            except Exception as e:
                print(f"LLM analysis failed: {e}. Using fallback analysis.")
                return self._fallback_analysis(stats)
        else:
            print("No API key provided. Using rule-based analysis.")
            return self._fallback_analysis(stats)
    
    def _calculate_image_stats(self, image: np.ndarray) -> Dict:
        """Calculate basic image statistics"""
        # Properly normalize to 8-bit for analysis
        img_normalized = np.clip(image, 0, 65535)
        img_8bit = (img_normalized / 65535 * 255).astype('uint8')
        gray = cv2.cvtColor(img_8bit, cv2.COLOR_RGB2GRAY)
        
        return {
            "mean_brightness": float(np.mean(gray)),
            "std_brightness": float(np.std(gray)),
            "min_brightness": float(np.min(gray)),
            "max_brightness": float(np.max(gray)),
            "histogram_peak": float(np.argmax(np.histogram(gray, bins=256)[0])),
            "star_density": self._estimate_star_density(gray)
        }
    
    def _estimate_star_density(self, gray: np.ndarray) -> float:
        """Estimate the density of stars in the image"""
        # Simple star detection using threshold and contours
        _, thresh = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter small contours (noise)
        star_count = sum(1 for c in contours if cv2.contourArea(c) > 2)
        return star_count / (gray.shape[0] * gray.shape[1]) * 10000
    
    def _fallback_analysis(self, stats: Dict) -> EnhancementPlan:
        """Rule-based enhancement when LLM is not available"""
        mean_brightness = stats["mean_brightness"]
        std_brightness = stats["std_brightness"]
        star_density = stats["star_density"]
        
        # More conservative default values with stronger noise reduction
        plan = EnhancementPlan(
            brightness_adjustment=0.0,
            contrast_adjustment=1.0,
            noise_reduction_strength=0.5,  # Increased for cleaner output
            star_enhancement_strength=0.2,  # Reduced to avoid enhancing noise
            color_balance={"r": 1.0, "g": 1.0, "b": 1.0},
            saturation_boost=1.02,  # Very subtle
            sharpening_amount=0.1,  # Reduced to avoid amplifying noise
            background_reduction=0.15,  # Gentle background reduction
            steps=[]
        )
        
        # Adjust based on brightness
        if mean_brightness < 50:
            plan.brightness_adjustment = 0.2
            plan.steps.append("Increase brightness for dark image")
        elif mean_brightness > 150:
            plan.brightness_adjustment = -0.1
            plan.steps.append("Reduce brightness for overexposed areas")
        
        # Adjust contrast based on std deviation
        if std_brightness < 30:
            plan.contrast_adjustment = 1.2
            plan.steps.append("Increase contrast for flat image")
        elif std_brightness > 80:
            plan.contrast_adjustment = 0.95
            plan.steps.append("Reduce contrast for high dynamic range")
        
        # Star density adjustments - more conservative
        if star_density > 5:
            plan.star_enhancement_strength = 0.3  # Reduced
            plan.sharpening_amount = 0.15  # Much gentler
            plan.steps.append("Gently enhance star visibility")
        
        # Always apply some noise reduction for astro photos
        plan.steps.append("Apply noise reduction for cleaner background")
        plan.steps.append("Reduce sky glow and light pollution")
        plan.steps.append("Balance colors for natural star colors")
        
        return plan
    
    def enhance_image(self, image: np.ndarray, plan: EnhancementPlan) -> np.ndarray:
        """Apply enhancement plan to the image"""
        print("Applying enhancements...")
        enhanced = image.copy().astype(np.float32)
        
        # Apply each enhancement step
        for i, step in enumerate(plan.steps, 1):
            print(f"  {i}. {step}")
        
        # 1. Apply noise reduction FIRST (before any enhancements that might amplify noise)
        if plan.noise_reduction_strength > 0:
            enhanced = self._reduce_noise(enhanced, plan.noise_reduction_strength)
        
        # 2. Background reduction (subtract sky glow)
        if plan.background_reduction > 0:
            enhanced = self._reduce_background(enhanced, plan.background_reduction)
        
        # 3. Brightness adjustment
        if plan.brightness_adjustment != 0:
            enhanced = self._adjust_brightness(enhanced, plan.brightness_adjustment)
        
        # 4. Contrast adjustment
        if plan.contrast_adjustment != 1.0:
            enhanced = self._adjust_contrast(enhanced, plan.contrast_adjustment)
        
        # 5. Color balance
        enhanced = self._apply_color_balance(enhanced, plan.color_balance)
        
        # 6. Star enhancement (after noise reduction to avoid enhancing noise)
        if plan.star_enhancement_strength > 0:
            enhanced = self._enhance_stars(enhanced, plan.star_enhancement_strength)
        
        # 7. Saturation boost
        if plan.saturation_boost != 1.0:
            enhanced = self._adjust_saturation(enhanced, plan.saturation_boost)
        
        # 8. Sharpening (apply lightly after noise reduction)
        if plan.sharpening_amount > 0:
            # Reduce sharpening amount to avoid amplifying remaining noise
            enhanced = self._sharpen_image(enhanced, plan.sharpening_amount * 0.5)
        
        # Ensure values are in valid range
        enhanced = np.clip(enhanced, 0, 65535)
        
        return enhanced.astype(np.uint16)
    
    def _reduce_background(self, image: np.ndarray, strength: float) -> np.ndarray:
        """Reduce background sky glow"""
        # Create a heavily blurred version (background estimate)
        background = cv2.GaussianBlur(image, (101, 101), 50)
        
        # Subtract background with strength factor
        result = image - (background * strength * 0.5)
        
        return np.clip(result, 0, 65535)
    
    def _adjust_brightness(self, image: np.ndarray, adjustment: float) -> np.ndarray:
        """Adjust image brightness"""
        # Convert adjustment from [-1, 1] to multiplier
        multiplier = 1.0 + adjustment
        return image * multiplier
    
    def _adjust_contrast(self, image: np.ndarray, factor: float) -> np.ndarray:
        """Adjust image contrast"""
        mean = np.mean(image)
        return (image - mean) * factor + mean
    
    def _apply_color_balance(self, image: np.ndarray, balance: Dict[str, float]) -> np.ndarray:
        """Apply color balance adjustments"""
        result = image.copy()
        result[:, :, 0] *= balance.get("r", 1.0)
        result[:, :, 1] *= balance.get("g", 1.0)
        result[:, :, 2] *= balance.get("b", 1.0)
        return result
    
    def _reduce_noise(self, image: np.ndarray, strength: float) -> np.ndarray:
        """Apply noise reduction with better preservation of star details"""
        # Properly normalize for 8-bit processing
        img_normalized = np.clip(image, 0, 65535)
        img_8bit = (img_normalized / 65535 * 255).astype('uint8')
        
        # Use Non-local Means Denoising for better star preservation
        denoised_channels = []
        for i in range(3):
            # Apply denoising to each channel
            # h: filter strength. Higher h removes more noise but removes image details too
            h = 3 + strength * 7  # Range 3-10
            denoised_channel = cv2.fastNlMeansDenoising(
                img_8bit[:, :, i], 
                None, 
                h=h,
                templateWindowSize=7,
                searchWindowSize=21
            )
            denoised_channels.append(denoised_channel)
        
        # Stack channels back together
        denoised = np.stack(denoised_channels, axis=2)
        
        # Convert back to 16-bit properly
        return (denoised.astype(np.float32) / 255 * 65535)
    
    def _enhance_stars(self, image: np.ndarray, strength: float) -> np.ndarray:
        """Enhance star visibility"""
        # Properly normalize to 8-bit
        img_normalized = np.clip(image, 0, 65535)
        img_8bit = (img_normalized / 65535 * 255).astype('uint8')
        gray = cv2.cvtColor(img_8bit, cv2.COLOR_RGB2GRAY)
        
        # Create star mask using adaptive threshold
        star_mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                         cv2.THRESH_BINARY, 15, -10)
        
        # Dilate stars slightly
        kernel = np.ones((3, 3), np.uint8)
        star_mask = cv2.dilate(star_mask, kernel, iterations=1)
        
        # Apply enhancement to star regions
        mask_3ch = cv2.cvtColor(star_mask, cv2.COLOR_GRAY2RGB).astype(np.float32) / 255
        enhanced = image * (1 + mask_3ch * strength * 0.3)  # Reduced strength multiplier
        
        return enhanced
    
    def _adjust_saturation(self, image: np.ndarray, factor: float) -> np.ndarray:
        """Adjust color saturation"""
        # Properly normalize to 8-bit
        img_normalized = np.clip(image, 0, 65535)
        img_8bit = (img_normalized / 65535 * 255).astype('uint8')
        hsv = cv2.cvtColor(img_8bit, cv2.COLOR_RGB2HSV).astype(np.float32)
        
        # Adjust saturation channel
        hsv[:, :, 1] *= factor
        hsv[:, :, 1] = np.clip(hsv[:, :, 1], 0, 255)
        
        # Convert back to RGB and then to 16-bit
        rgb = cv2.cvtColor(hsv.astype('uint8'), cv2.COLOR_HSV2RGB)
        return (rgb.astype(np.float32) / 255 * 65535)
    
    def _sharpen_image(self, image: np.ndarray, amount: float) -> np.ndarray:
        """Apply sharpening filter"""
        # Create sharpening kernel
        kernel = np.array([[-1, -1, -1],
                          [-1, 9, -1],
                          [-1, -1, -1]]) * amount
        kernel[1, 1] = 1 + 8 * amount
        
        # Properly normalize to 8-bit
        img_normalized = np.clip(image, 0, 65535)
        img_8bit = (img_normalized / 65535 * 255).astype('uint8')
        sharpened = cv2.filter2D(img_8bit, -1, kernel)
        
        # Convert back to 16-bit
        return (sharpened.astype(np.float32) / 255 * 65535)
    
    def save_enhanced_image(self, image: np.ndarray, output_path: str):
        """Save the enhanced image"""
        print(f"Saving enhanced image to: {output_path}")
        
        # Ensure image is properly clipped to valid range
        image = np.clip(image, 0, 65535)
        
        # Convert to 8-bit for saving as JPEG/PNG
        img_8bit = (image / 65535 * 255).astype('uint8')
        
        # Convert RGB to BGR for OpenCV
        img_bgr = cv2.cvtColor(img_8bit, cv2.COLOR_RGB2BGR)
        
        # Save with high quality
        if output_path.lower().endswith('.jpg') or output_path.lower().endswith('.jpeg'):
            cv2.imwrite(output_path, img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        else:
            cv2.imwrite(output_path, img_bgr)
        
        # Also save as 16-bit TIFF for maximum quality
        tiff_path = output_path.rsplit('.', 1)[0] + '_16bit.tiff'
        img_bgr_16 = cv2.cvtColor(image.astype(np.uint16), cv2.COLOR_RGB2BGR)
        cv2.imwrite(tiff_path, img_bgr_16)
        print(f"Also saved 16-bit version: {tiff_path}")
    
    def process(self, input_path: str, output_path: Optional[str] = None):
        """Main processing pipeline"""
        # Generate output path if not provided
        if output_path is None:
            input_file = Path(input_path)
            output_path = str(input_file.parent / f"{input_file.stem}_enhanced.jpg")
        
        try:
            # Read image file (supports CR2, PNG, JPG, TIFF, etc.)
            image = self.read_image(input_path)
            
            # Analyze image and get enhancement plan
            plan = self.analyze_image_with_llm(image)
            
            # Apply enhancements
            enhanced = self.enhance_image(image, plan)
            
            # Save result
            self.save_enhanced_image(enhanced, output_path)
            
            print(f"\nEnhancement complete! Output saved to: {output_path}")
            
        except Exception as e:
            print(f"Error processing image: {e}")
            raise


def main():
    parser = argparse.ArgumentParser(
        description="Enhance star photos using AI-powered analysis (supports CR2, PNG, JPG, TIFF, etc.)"
    )
    parser.add_argument(
        "input",
        help="Path to input image file (CR2, PNG, JPG, TIFF, etc.)"
    )
    parser.add_argument(
        "-o", "--output",
        help="Output file path (default: input_enhanced.jpg)",
        default=None
    )
    parser.add_argument(
        "--api-key",
        help="OpenAI API key (or set OPENAI_API_KEY env variable)",
        default=None
    )
    
    args = parser.parse_args()
    
    # Check if input file exists
    if not os.path.exists(args.input):
        print(f"Error: Input file '{args.input}' not found")
        sys.exit(1)
    
    # Create enhancer and process
    enhancer = StarPhotoEnhancer(api_key=args.api_key)
    enhancer.process(args.input, args.output)


if __name__ == "__main__":
    main()