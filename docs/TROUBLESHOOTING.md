# Coral TPU Troubleshooting Guide

## Common Issues and Solutions

### Hardware Detection Issues

#### Problem: Coral TPU not detected

**Symptoms:**
- `lsusb` doesn't show the device
- Python scripts fail with "No Coral device found"

**Solutions:**

1. **Check USB connection:**
   ```bash
   lsusb | grep -i coral
   lsusb | grep 18d1:9302
   ```

2. **Verify USB permissions:**
   ```bash
   # Check current permissions
   ls -la /dev/bus/usb/
   
   # Set permissions (temporary)
   sudo chmod 666 /dev/bus/usb/XXX/YYY
   
   # Make permanent with udev rules
   sudo nano /etc/udev/rules.d/99-coral.rules
   ```

3. **Udev rules for Coral TPU:**
   ```bash
   # Create udev rule file
   sudo nano /etc/udev/rules.d/99-coral.rules
   
   # Add this content:
   SUBSYSTEM=="usb", ATTRS{idVendor}=="18d1", ATTRS{idProduct}=="9302", MODE="0666"
   
   # Reload udev rules
   sudo udevadm control --reload-rules
   sudo udevadm trigger
   ```

4. **Check kernel modules:**
   ```bash
   lsmod | grep -i coral
   lsmod | grep -i usb
   
   # Load USB module if needed
   sudo modprobe usbcore
   ```

### Model Loading Issues

#### Problem: Model file not found

**Symptoms:**
- `FileNotFoundError: no checkpoint for 'model.tflite'`

**Solutions:**

1. **Verify model file exists:**
   ```python
   import pathlib
   model_path = pathlib.Path("model.tflite")
   print(f"Model exists: {model_path.exists()}")
   ```

2. **Check model path:**
   ```bash
   # List available models
   ls -la tinycoral/models/
   
   # Check if model is in test_data
   find . -name "*.tflite" | grep mobilenet
   ```

3. **Download missing models:**
   ```python
   from coral import model_files
   
   # Download specific model
   model_files.ensure_model("mobilenet_v2_1.0_224_quant_edgetpu.tflite")
   ```

#### Problem: Model format incompatibility

**Symptoms:**
- `RuntimeError: Invalid model format`
- Model loads but produces incorrect results

**Solutions:**

1. **Verify model is compiled for Edge TPU:**
   ```bash
   # Check model file size (compiled models are typically smaller)
   ls -lh model.tflite
   
   # Recompile if needed
   edgetpu_compiler model.tflite
   ```

2. **Check input dimensions:**
   ```python
   import coral_reborn as cr
   
   clf = cr.Classifier("model.tflite", "max")
   print(f"Expected input shape: {clf.shape}")
   ```

### Runtime Issues

#### Problem: Coral is in use by another process

**Symptoms:**
- `RuntimeError: the Coral is in use by another process (pid XXX)`

**Solutions:**

1. **Find and kill the conflicting process:**
   ```bash
   # Find processes using the TPU
   ps aux | grep python
   
   # Kill the specific process
   kill <PID>
   
   # Or kill all Python processes
   pkill -f python
   ```

2. **Check for zombie processes:**
   ```bash
   # List all processes
   ps aux | grep -i coral
   
   # Check for orphaned processes
   ps -ef | grep defunct
   ```

3. **Restart the TPU:**
   ```bash
   # Unplug and replug the Coral TPU
   # Or use the boot script
   python boot_coral.py --elevated
   ```

#### Problem: Inference hangs or crashes

**Symptoms:**
- Script freezes during inference
- Segmentation fault or crash

**Solutions:**

1. **Check system resources:**
   ```bash
   # Monitor memory usage
   free -h
   
   # Check CPU usage
   htop
   
   # Monitor temperature
   sensors
   ```

2. **Verify model compatibility:**
   ```python
   # Test with a simple model first
   clf = cr.Classifier("mobilenet_v2_1.0_224_quant_edgetpu.tflite", "max")
   
   # Test with small image
   image = cr.load_image("small_test.jpg", (224, 224))
   result = clf.classify(image)
   ```

3. **Check for memory leaks:**
   ```python
   import gc
   import psutil
   
   def check_memory():
       process = psutil.Process()
       print(f"Memory usage: {process.memory_info().rss / 1024 / 1024:.2f} MB")
   
   # Call before and after inference
   check_memory()
   result = clf.classify(image)
   check_memory()
   ```

### Performance Issues

#### Problem: Slow inference

**Symptoms:**
- Inference takes longer than expected
- High latency

**Solutions:**

1. **Check clock speed:**
   ```python
   # Use max clock for better performance
   clf = cr.Classifier("model.tflite", "max")
   ```

2. **Optimize input preprocessing:**
   ```python
   import cv2
   
   def load_image_optimized(path, target_size):
       # Use OpenCV for faster loading
       img = cv2.imread(path)
       img = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)
       img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
       return img
   ```

3. **Batch process images:**
   ```python
   from concurrent.futures import ThreadPoolExecutor
   
   def batch_process(images, model_path, labels):
       with cr.Classifier(model_path, "max") as clf:
           with ThreadPoolExecutor(max_workers=4) as executor:
               futures = [executor.submit(classify_single, img, clf, labels) 
                          for img in images]
               
               return [future.result() for future in as_completed(futures)]
   ```

### Environment Issues

#### Problem: Python environment conflicts

**Symptoms:**
- Import errors
- Version mismatches

**Solutions:**

1. **Verify Python version:**
   ```bash
   python --version
   # Should be 3.12 or higher
   ```

2. **Check virtual environment:**
   ```bash
   # Activate virtual environment
   source .venv/bin/activate
   
   # Verify packages
   pip list | grep -i coral
   pip list | grep -i tensorflow
   ```

3. **Reinstall dependencies:**
   ```bash
   # Create fresh virtual environment
   python -m venv .venv_fresh
   source .venv_fresh/bin/activate
   
   # Install dependencies
   pip install -e .
   ```

### Debug Mode

Enable detailed logging for troubleshooting:

```python
import logging

# Enable debug logging
logging.basicConfig(level=logging.DEBUG)

# This will show detailed Coral TPU operations
```

## Diagnostic Tools

### System Information

```bash
# Check USB devices
lsusb -v | grep -A 10 -B 5 coral

# Check kernel messages
dmesg | grep -i coral

# Check system logs
journalctl -f | grep -i coral
```

### Python Diagnostics

```python
import sys
import platform

def diagnose_environment():
    print(f"Python version: {sys.version}")
    print(f"Platform: {platform.platform()}")
    print(f"Architecture: {platform.architecture()}")
    
    try:
        import coral_reborn as cr
        print(f"Coral Reborn version: {cr.__version__}")
    except ImportError:
        print("Coral Reborn not installed")
    
    try:
        import tensorflow as tf
        print(f"TensorFlow version: {tf.__version__}")
    except ImportError:
        print("TensorFlow not installed")

diagnose_environment()
```

## Getting Help

### Community Resources

1. **GitHub Issues**: [CoralTPU-Reborn Issues](https://github.com/duan78/CoralTPU-Reborn/issues)
2. **Google Groups**: [Edge TPU Forum](https://groups.google.com/a/coral.ai/g/edge-tpu)
3. **Reddit**: r/GoogleCoral

### Reporting Bugs

When reporting bugs, include:

1. **System information:**
   ```bash
   uname -a
   python --version
   lsusb | grep coral
   ```

2. **Error messages:**
   - Full traceback
   - Error output

3. **Steps to reproduce:**
   - Exact commands used
   - Input data (if possible)

4. **Expected vs actual behavior**

## Prevention

### Best Practices

1. **Always use virtual environments**
2. **Keep dependencies updated**
3. **Monitor system resources**
4. **Test with small inputs first**
5. **Use appropriate error handling**
6. **Regular hardware checks**

### Maintenance

1. **Regular updates:**
   ```bash
   # Update repository
   git pull origin main
   
   # Update dependencies
   pip install -U -r requirements.txt
   ```

2. **Hardware maintenance:**
   - Check USB connections regularly
   - Monitor temperature during extended use
   - Clean dust from ports and fans
