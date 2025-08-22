# CR2 Star Photo Enhancer

An intelligent Python program that automatically enhances CR2 (Canon RAW) photos of stars using machine learning and computer vision techniques.

## Features

- **Automatic CR2 Processing**: Reads and processes Canon RAW files
- **AI-Powered Analysis**: Uses OpenAI's Vision API to analyze star photos and determine optimal enhancements
- **Fallback Processing**: Works without API key using rule-based enhancement
- **Specialized Astrophotography Enhancements**:
  - Background sky glow reduction
  - Star enhancement and sharpening
  - Noise reduction while preserving star details
  - Color balance optimization
  - Light pollution reduction
  - Contrast and brightness adjustments

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. (Optional) Set up OpenAI API key for AI-powered analysis:
```bash
export OPENAI_API_KEY="your-api-key-here"
```

## Usage

### Basic usage:
```bash
python star_enhancer.py your_photo.cr2
```

### With custom output:
```bash
python star_enhancer.py your_photo.cr2 -o enhanced_stars.jpg
```

### With API key:
```bash
python star_enhancer.py your_photo.cr2 --api-key "your-api-key"
```

## Testing

Run the test script to see the enhancer in action with a synthetic star field:
```bash
python test_enhancer.py
```

This creates a test star field image and demonstrates the enhancement pipeline.

## Enhancement Process

1. **Image Analysis**: The program analyzes the star photo to determine:
   - Overall brightness and contrast levels
   - Star density and distribution
   - Background sky glow intensity
   - Noise levels

2. **Enhancement Plan**: Based on analysis, it creates a plan including:
   - Brightness and contrast adjustments
   - Noise reduction strength
   - Star enhancement parameters
   - Color balance corrections
   - Background reduction amount

3. **Processing Steps**:
   - Background sky glow subtraction
   - Brightness and contrast optimization
   - Color balance adjustment
   - Noise reduction (preserves star details)
   - Star enhancement and sharpening
   - Saturation adjustment for star colors

## Output

The program saves:
- Enhanced image in JPEG format (high quality)
- 16-bit TIFF version for maximum quality preservation

## Requirements

- Python 3.8+
- Canon CR2 files (or use test script for synthetic images)
- OpenAI API key (optional, for AI analysis)