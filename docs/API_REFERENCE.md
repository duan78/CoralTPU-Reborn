# Coral TPU API Reference

## Core Classes

### Classifier

```python
class Classifier:
    """Image classification with Edge TPU"""
    
    def __init__(self, model_path, clock="max"):
        """Initialize classifier with model and clock speed
        
        Args:
            model_path: Path to .tflite model file
            clock: "high" (250 MHz) or "max" (500 MHz)
        """
    
    def classify(self, image, top_k=5):
        """Classify an image
        
        Args:
            image: Preprocessed image array (H, W, C)
            top_k: Number of top results to return
            
        Returns:
            List of (score, class_id) tuples
        """
    
    def load_image(self, path, target_size):
        """Load and preprocess image for classification"""
```

### Detector

```python
class Detector:
    """Object detection with Edge TPU"""
    
    def __init__(self, model_path, clock="max", score=0.5):
        """Initialize detector with model, clock speed, and score threshold
        
        Args:
            model_path: Path to .tflite model file
            clock: "high" (250 MHz) or "max" (500 MHz)
            score: Minimum confidence score (0.0-1.0)
        """
    
    def detect(self, image):
        """Detect objects in an image
        
        Args:
            image: Preprocessed image array (H, W, C)
            
        Returns:
            List of Detection objects with cls, score, box attributes
        """
```

## Utility Functions

### Image Processing

```python
def load_image(path, target_size):
    """Load and preprocess image
    
    Args:
        path: Path to image file or BytesIO object
        target_size: Target size as (height, width)
        
    Returns:
        Preprocessed image array ready for TPU
    """

def draw(image, detections, labels):
    """Draw detection results on image
    
    Args:
        image: Original image array
        detections: List of Detection objects
        labels: List of class labels
        
    Returns:
        Image with drawn detections
    """
```

### Model Management

```python
def read_labels(path):
    """Read labels from file
    
    Args:
        path: Path to labels file
        
    Returns:
        List of label strings
    """

def model_files:
    """Model file management utilities"""
    
    VISION = {
        "mobilenet_v2_1.0_224_quant_edgetpu.tflite": {...},
        "ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite": {...},
        # ... other models
    }
    
    LLM = {
        "fr-base-16k": {...},
        "tinystories-fr-11m": {...},
        # ... other models
    }
```

## Detection Object

```python
class Detection:
    """Object detection result"""
    
    cls: int          # Class ID
    score: float      # Confidence score (0.0-1.0)
    box: tuple        # Bounding box (x1, y1, x2, y2)
```

## Examples

### Basic Classification

```python
import coral_reborn as cr

# Initialize classifier
clf = cr.Classifier("mobilenet_v2_1.0_224_quant_edgetpu.tflite", "max")

# Load and classify image
image = cr.load_image("picture.jpg", (224, 224))
results = clf.classify(image)

for score, class_id in results:
    print(f"{score:.1%} - {class_id}")
```

### Basic Detection

```python
import coral_reborn as cr

# Initialize detector
det = cr.Detector("ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite", "max")

# Detect objects in image
image = cr.load_image("picture.jpg", (300, 300))
detections = det.detect(image)

for detection in detections:
    print(f"Class: {detection.cls}, Score: {detection.score:.2f}")
    print(f"Box: {detection.box}")
```

### Drawing Results

```python
import coral_reborn as cr

# Load image and detect objects
image = cr.load_image("picture.jpg", (300, 300))
detections = det.detect(image)

# Draw detections
result_image = cr.draw(image, detections, labels)

# Save result
from PIL import Image
Image.fromarray(result_image).save("detected.jpg")
```

## Error Handling

```python
try:
    clf = cr.Classifier("model.tflite", "max")
    results = clf.classify(image)
except FileNotFoundError:
    print("Model file not found")
except RuntimeError as e:
    print(f"TPU error: {e}")
except Exception as e:
    print(f"Unexpected error: {e}")
```

## Performance Tips

1. **Warm up models** before timing measurements
2. **Use appropriate input sizes** for your models
3. **Choose optimal clock speeds** for your use case
4. **Batch process images** when possible
5. **Monitor system resources** during operation
