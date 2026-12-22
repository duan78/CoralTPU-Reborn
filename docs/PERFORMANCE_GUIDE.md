# Coral TPU Performance Guide

## Overview

This guide covers performance optimization techniques for the Coral TPU and strategies to maximize throughput while maintaining accuracy.

## Performance Metrics

### Key Metrics

1. **Latency**: Time per inference (ms)
2. **Throughput**: Inferences per second
3. **Accuracy**: Model prediction quality
4. **Power Consumption**: Energy efficiency
5. **Memory Usage**: RAM and TPU memory utilization

### Benchmarking Tools

```bash
# Classification benchmark
python examples/benchmark.py --mode classify \
    --model mobilenet_v2_1.0_224_quant_edgetpu.tflite \
    --labels imagenet_labels.txt \
    --images test_images/*.jpg \
    --iterations 10

# Detection benchmark
python examples/benchmark.py --mode detect \
    --model ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite \
    --labels coco_ssd.txt \
    --images test_images/*.jpg \
    --iterations 10
```

## Optimization Strategies

### 1. Model Selection

Choose models based on your performance requirements:

| Model | Input Size | Latency | Accuracy | Use Case |
|-------|------------|---------|----------|----------|
| MobileNet V2 | 224x224 | ~2ms | High | General classification |
| SSD MobileNet V2 | 300x300 | ~25ms | High | Object detection |
| Face Detector | 128x128 | ~5ms | Medium | Face detection |
| TinyStories-15M | Variable | ~500 tok/s | Medium | Text generation |

### 2. Clock Speed Optimization

```python
# Low power mode (250 MHz)
clf = cr.Classifier("model.tflite", "high")

# Maximum performance mode (500 MHz)
clf = cr.Classifier("model.tflite", "max")
```

**Trade-offs:**
- **High clock**: 2x speed, 1.5x power consumption
- **Low clock**: Better for battery-powered devices

### 3. Batch Processing

Process multiple images efficiently:

```python
from concurrent.futures import ThreadPoolExecutor

def batch_classify(images, model_path, labels):
    with cr.Classifier(model_path, "max") as clf:
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(classify_single, img, clf, labels) 
                      for img in images]
            
            return [future.result() for future in as_completed(futures)]
```

### 4. Memory Management

#### TPU Memory Limits

- **Total TPU memory**: ~8 MB
- **Model parameters**: Must fit within this limit
- **Activation memory**: Depends on input size and model architecture

#### Optimization Techniques

```python
# Use smaller models for memory-constrained environments
clf = cr.Classifier("small_model.tflite", "high")

# Process images in batches to manage memory
batch_size = 4
for i in range(0, len(images), batch_size):
    batch = images[i:i+batch_size]
    # Process batch
```

### 5. Input Preprocessing

#### Efficient Image Loading

```python
import cv2
import numpy as np

def load_image_optimized(path, target_size):
    """Load and preprocess image efficiently"""
    # Read with OpenCV (faster than PIL for large images)
    img = cv2.imread(path)
    
    # Resize with INTER_AREA for downscaling
    img = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)
    
    # Convert BGR to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    return img
```

#### Memory-Efficient Processing

```python
# Process images in chunks to avoid memory spikes
def process_in_chunks(image_paths, chunk_size=10):
    for i in range(0, len(image_paths), chunk_size):
        chunk = image_paths[i:i+chunk_size]
        # Process chunk
        yield chunk
```

## Performance Monitoring

### Real-time Metrics

```python
import time
import psutil

class PerformanceMonitor:
    def __init__(self):
        self.start_time = time.time()
        self.inference_count = 0
        
    def record_inference(self, latency_ms):
        self.inference_count += 1
        
    def get_metrics(self):
        elapsed = time.time() - self.start_time
        return {
            'total_inferences': self.inference_count,
            'throughput': self.inference_count / elapsed if elapsed > 0 else 0,
            'cpu_usage': psutil.cpu_percent(),
            'memory_usage': psutil.virtual_memory().percent
        }
```

### Temperature Monitoring

```python
import psutil

def get_temperature():
    """Get system temperature (if available)"""
    try:
        temps = psutil.sensors_temperatures()
        if 'coretemp' in temps:
            return temps['coretemp'][0].current
        elif 'cpu_thermal' in temps:
            return temps['cpu_thermal'][0].current
    except:
        pass
    return None
```

## Hardware-Specific Optimizations

### Raspberry Pi

```python
# Use GPIO for hardware acceleration control
import RPi.GPIO as GPIO

# Set performance mode
GPIO.setmode(GPIO.BCM)
GPIO.setup(18, GPIO.OUT)
pwm = GPIO.PWM(18, 50)
pwm.start(0)  # Low duty cycle for low power
```

### Jetson Nano

```bash
# Use NVIDIA's performance mode
sudo jetson_clocks --fan
sudo nvpmodel -m 0  # MAXN mode
```

### Desktop/Server

```bash
# Monitor TPU usage
watch -n 1 'lsusb | grep -i coral'

# Check system resources
htop
iotop
```

## Benchmarking Results

### Reference Performance (Coral TPU USB)

| Model | Clock | Latency | Throughput | Accuracy |
|-------|-------|---------|------------|----------|
| MobileNet V2 | max | 2.3ms | 435 FPS | 99.6% |
| SSD MobileNet V2 | max | 24.8ms | 40 FPS | 98.0% |
| Face Detector | max | 5.1ms | 196 FPS | 95.2% |

### CPU Comparison

| Model | TPU Latency | CPU Latency | Speedup |
|-------|-------------|-------------|---------|
| MobileNet V2 | 2.3ms | 16.3ms | 7.1x |
| SSD MobileNet V2 | 24.8ms | 89.2ms | 3.6x |

## Troubleshooting Performance Issues

### Common Problems

1. **Low throughput**
   - Check clock speed settings
   - Verify no other processes using TPU
   - Monitor system temperature

2. **High latency**
   - Use appropriate input sizes
   - Optimize image preprocessing
   - Consider model quantization

3. **Memory issues**
   - Use smaller models
   - Process images in batches
   - Monitor memory usage

### Debug Commands

```bash
# Check TPU status
lsusb | grep -i coral

# Monitor system resources
htop
iotop
free -h

# Check temperature
sensors
```

## Best Practices

1. **Always warm up models** before timing measurements
2. **Use appropriate input sizes** for your models
3. **Choose optimal clock speeds** for your use case
4. **Batch process images** when possible
5. **Monitor system resources** during operation
6. **Implement error handling** for hardware failures
7. **Use efficient image preprocessing**
8. **Consider memory constraints** in deployment

## Resources

- [Coral TPU Performance Documentation](https://coral.ai/docs/edgetpu/performance/)
- [Model Optimization Guide](https://coral.ai/docs/edgetpu/model-optimization/)
- [Performance Benchmarking Tools](https://github.com/google-coral/edgetpu)
