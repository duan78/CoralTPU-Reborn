# Coral TPU Integration Guide

## Overview

This guide covers integrating the Coral TPU into your applications and projects.

## Quick Start

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/duan78/CoralTPU-Reborn.git
   cd CoralTPU-Reborn
   ```

2. **Set up the environment:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Linux/Mac
   # or
   .venv\Scripts\activate     # Windows
   
   pip install -e .
   ```

3. **Verify hardware detection:**
   ```bash
   lsusb | grep -i coral
   ```

### Basic Usage

#### Image Classification

```python
import coral_reborn as cr

# Load a model
clf = cr.Classifier("mobilenet_v2_1.0_224_quant_edgetpu.tflite", "max")

# Classify an image
image = cr.load_image("picture.jpg", (224, 224))
results = clf.classify(image)

for score, class_id in results:
    print(f"{score:.1%} - {class_id}")
```

#### Object Detection

```python
import coral_reborn as cr

# Load a detection model
det = cr.Detector("ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite", "max")

# Detect objects in an image
image = cr.load_image("picture.jpg", (300, 300))
detections = det.detect(image)

for detection in detections:
    print(f"Class: {detection.cls}, Score: {detection.score:.2f}")
    print(f"Box: {detection.box}")
```

## Advanced Features

### Batch Processing

For efficient processing of multiple images:

```python
from examples.batch_classify import classify_single_image
from concurrent.futures import ThreadPoolExecutor

# Process images in parallel
with ThreadPoolExecutor(max_workers=4) as executor:
    futures = [executor.submit(classify_single_image, img_path, clf, labels) 
               for img_path in image_list]
    
    for future in as_completed(futures):
        result = future.result()
        # Process result
```

### Real-time Detection

For video streams or webcam feeds:

```python
from examples.realtime_detect import main
import sys

# Set up command line arguments
sys.argv = ['realtime_detect.py', '--source', '0', '--score-threshold', '0.5']
main()
```

### Performance Benchmarking

Measure performance on your specific hardware:

```python
from examples.benchmark import benchmark_classification, benchmark_detection

# Benchmark classification
results = benchmark_classification(
    model_path="mobilenet_v2_1.0_224_quant_edgetpu.tflite",
    labels_path="imagenet_labels.txt",
    image_paths=["img1.jpg", "img2.jpg"],
    clock="max",
    iterations=10
)

# Benchmark detection
results = benchmark_detection(
    model_path="ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite",
    labels_path="coco_ssd.txt",
    image_paths=["img1.jpg", "img2.jpg"],
    clock="max",
    iterations=10
)
```

## Integration Examples

### Web Application

```python
from fastapi import FastAPI, File, UploadFile
import coral_reborn as cr
import io

app = FastAPI()

@app.post("/classify")
async def classify_image(file: UploadFile = File(...)):
    # Read image from upload
    contents = await file.read()
    image = cr.load_image(io.BytesIO(contents), (224, 224))
    
    # Classify with Coral TPU
    clf = cr.Classifier("mobilenet_v2_1.0_224_quant_edgetpu.tflite", "max")
    results = clf.classify(image)
    
    return {"results": [{"score": score, "class": class_id} for score, class_id in results]}
```

### IoT Device Integration

```python
import time
from picamera import PiCamera
import coral_reborn as cr

# Initialize camera and Coral TPU
camera = PiCamera()
clf = cr.Classifier("mobilenet_v2_1.0_224_quant_edgetpu.tflite", "max")

while True:
    # Capture image
    camera.capture('temp.jpg')
    
    # Classify
    image = cr.load_image('temp.jpg', (224, 224))
    results = clf.classify(image)
    
    # Process results
    for score, class_id in results:
        if score > 0.8:  # High confidence
            print(f"Detected: {class_id} with {score:.1%} confidence")
    
    time.sleep(1)
```

## Performance Optimization

### Clock Speed Selection

- **high (250 MHz)**: Lower power consumption, good for battery-powered devices
- **max (500 MHz)**: Maximum performance, recommended for desktop/server use

### Model Selection

Choose models based on your use case:

| Use Case | Recommended Model | Input Size | Speed |
|----------|------------------|------------|-------|
| Image Classification | MobileNet V2 | 224x224 | ~2ms |
| Object Detection | SSD MobileNet V2 | 300x300 | ~25ms |
| Face Detection | Face Detector | 128x128 | ~5ms |

### Memory Management

For memory-constrained environments:

```python
# Use smaller models
clf = cr.Classifier("small_model.tflite", "high")

# Process images in batches
batch_size = 4
for i in range(0, len(images), batch_size):
    batch = images[i:i+batch_size]
    # Process batch
```

## Troubleshooting

### Common Issues

1. **Coral TPU not detected**
   ```bash
   # Check USB connection
   lsusb | grep -i coral
   
   # Check permissions
   sudo chmod 666 /dev/bus/usb/XXX/YYY
   ```

2. **Model loading errors**
   ```python
   # Verify model file exists
   import pathlib
   model_path = pathlib.Path("model.tflite")
   if not model_path.exists():
       print(f"Model file not found: {model_path}")
   ```

3. **Performance issues**
   - Check clock speed settings
   - Verify no other processes are using the TPU
   - Monitor system temperature

### Debug Mode

Enable debug logging:

```python
import logging
logging.basicConfig(level=logging.DEBUG)

# This will show detailed Coral TPU operations
```

## Best Practices

1. **Always warm up** the model before timing measurements
2. **Use appropriate input sizes** for your models
3. **Monitor system temperature** during extended use
4. **Implement error handling** for hardware failures
5. **Use batching** for multiple images when possible
6. **Choose the right clock speed** for your use case

## Resources

- [Coral TPU Documentation](https://coral.ai/docs/)
- [Edge TPU Compiler](https://coral.ai/docs/edgetpu/compiler/)
- [Model Zoo](https://coral.ai/models/)
- [Community Forum](https://groups.google.com/a/coral.ai/g/edge-tpu)
