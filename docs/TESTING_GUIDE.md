# Coral TPU Testing Guide

## Overview

This guide covers comprehensive testing strategies for the Coral TPU project, including unit tests, integration tests, performance tests, and hardware validation.

## Test Structure

```
tests/
├── test_core.py              # Core functionality tests
├── test_codegen.py           # Code generation tests
├── test_codegen_conv.py      # Convolution code generation
├── test_codegen_conv2d.py    # 2D convolution tests
├── test_codegen_fused.py     # Fused operations tests
├── test_codegen_layer.py     # Layer generation tests
├── test_codegen_attention.py # Attention mechanism tests
└── conftest.py               # pytest configuration
```

## Running Tests

### Basic Test Execution

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_core.py -v

# Run with coverage
pytest tests/ --cov=coral --cov-report=html

# Run specific test
pytest tests/test_core.py::TestLLMConfiguration -v
```

### Test Categories

#### Unit Tests

```python
# tests/test_unit.py
import pytest
import coral_reborn as cr

class TestClassifier:
    def test_classifier_initialization(self):
        """Test classifier initialization"""
        clf = cr.Classifier("mobilenet_v2_1.0_224_quant_edgetpu.tflite", "max")
        assert clf is not None
        assert clf.shape == (224, 224, 3)
    
    def test_classification(self):
        """Test image classification"""
        clf = cr.Classifier("mobilenet_v2_1.0_224_quant_edgetpu.tflite", "max")
        image = cr.load_image("detections/bird.jpg", (224, 224))
        results = clf.classify(image)
        
        assert len(results) > 0
        assert all(isinstance(score, float) for score, _ in results)
        assert all(isinstance(class_id, int) for _, class_id in results)

class TestDetector:
    def test_detector_initialization(self):
        """Test detector initialization"""
        det = cr.Detector("ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite", "max")
        assert det is not None
    
    def test_detection(self):
        """Test object detection"""
        det = cr.Detector("ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite", "max")
        image = cr.load_image("detections/bird.jpg", (300, 300))
        detections = det.detect(image)
        
        assert isinstance(detections, list)
        for detection in detections:
            assert hasattr(detection, 'cls')
            assert hasattr(detection, 'score')
            assert hasattr(detection, 'box')
```

#### Integration Tests

```python
# tests/test_integration.py
import pytest
import subprocess
import sys

class TestIntegration:
    def test_classify_example(self):
        """Test classify example script"""
        result = subprocess.run([
            sys.executable, "examples/classify.py", 
            "detections/bird.jpg", "--clock", "max"
        ], capture_output=True, text=True)
        
        assert result.returncode == 0
        assert "chickadee" in result.stdout
    
    def test_detect_example(self):
        """Test detect example script"""
        result = subprocess.run([
            sys.executable, "examples/detect.py", 
            "detections/bird.jpg", "--score", "0.5"
        ], capture_output=True, text=True)
        
        assert result.returncode == 0
        assert "bird" in result.stdout
    
    def test_llm_server(self):
        """Test LLM server startup"""
        # Start server in background
        process = subprocess.Popen([
            sys.executable, "examples/llm_server.py", 
            "--port", "8462"
        ])
        
        try:
            # Wait for server to start
            import time
            time.sleep(5)
            
            # Test server endpoint
            import requests
            response = requests.get("http://localhost:8462/v1/models")
            assert response.status_code == 200
            
        finally:
            process.terminate()
```

#### Performance Tests

```python
# tests/test_performance.py
import pytest
import time
import coral_reborn as cr

class TestPerformance:
    def test_classification_latency(self):
        """Test classification latency"""
        clf = cr.Classifier("mobilenet_v2_1.0_224_quant_edgetpu.tflite", "max")
        image = cr.load_image("detections/bird.jpg", (224, 224))
        
        # Warmup
        for _ in range(3):
            clf.classify(image)
        
        # Measure latency
        start_time = time.perf_counter()
        clf.classify(image)
        latency = (time.perf_counter() - start_time) * 1000
        
        assert latency < 10  # Should be under 10ms
    
    def test_detection_latency(self):
        """Test detection latency"""
        det = cr.Detector("ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite", "max")
        image = cr.load_image("detections/bird.jpg", (300, 300))
        
        # Warmup
        for _ in range(3):
            det.detect(image)
        
        # Measure latency
        start_time = time.perf_counter()
        det.detect(image)
        latency = (time.perf_counter() - start_time) * 1000
        
        assert latency < 50  # Should be under 50ms
    
    def test_throughput(self):
        """Test throughput"""
        clf = cr.Classifier("mobilenet_v2_1.0_224_quant_edgetpu.tflite", "max")
        image = cr.load_image("detections/bird.jpg", (224, 224))
        
        # Warmup
        for _ in range(3):
            clf.classify(image)
        
        # Measure throughput
        num_iterations = 100
        start_time = time.perf_counter()
        for _ in range(num_iterations):
            clf.classify(image)
        total_time = time.perf_counter() - start_time
        
        throughput = num_iterations / total_time
        assert throughput > 50  # Should be over 50 FPS
```

#### Hardware Tests

```python
# tests/test_hardware.py
import pytest
import subprocess
import platform

class TestHardware:
    def test_coral_detection(self):
        """Test Coral TPU detection"""
        result = subprocess.run(["lsusb"], capture_output=True, text=True)
        
        # Check for Google device (Coral TPU)
        assert "Google Inc." in result.stdout or "18d1:9302" in result.stdout
    
    def test_usb_permissions(self):
        """Test USB permissions"""
        result = subprocess.run(["ls", "-la", "/dev/bus/usb/"], capture_output=True, text=True)
        
        # Check for readable USB devices
        assert "crw-rw-rw-" in result.stdout or "crw-rw----" in result.stdout
    
    def test_system_compatibility(self):
        """Test system compatibility"""
        system = platform.system()
        assert system in ["Linux", "Windows"], f"Unsupported system: {system}"
```

## Test Configuration

### pytest.ini

```ini
[tool:pytest]
testpaths = tests
python_files = test_*.py
python_classes = Test*
python_functions = test_*
addopts = 
    --strict-markers
    --disable-warnings
    --maxfail=5
    --durations=10
markers =
    slow: marks tests as slow (deselect with '-m "not slow"')
    hardware: marks tests that require hardware
    integration: marks integration tests
    performance: marks performance tests
```

### conftest.py

```python
# tests/conftest.py
import pytest
import pathlib
import sys

# Add project root to Python path
project_root = pathlib.Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

@pytest.fixture(scope="session")
def model_path():
    """Provide model path for tests"""
    return "mobilenet_v2_1.0_224_quant_edgetpu.tflite"

@pytest.fixture(scope="session")
def labels_path():
    """Provide labels path for tests"""
    return "imagenet_labels.txt"

@pytest.fixture(scope="session")
def test_image():
    """Provide test image path"""
    return "detections/bird.jpg"

@pytest.fixture
def classifier(model_path):
    """Provide initialized classifier"""
    import coral_reborn as cr
    return cr.Classifier(model_path, "max")

@pytest.fixture
def detector():
    """Provide initialized detector"""
    import coral_reborn as cr
    return cr.Detector("ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite", "max")
```

## Continuous Integration

### GitHub Actions Workflow

```yaml
# .github/workflows/test.yml
name: Tests

on:
  push:
    branches: [ main ]
  pull_request:
    branches: [ main ]

jobs:
  test:
    runs-on: ubuntu-latest
    
    strategy:
      matrix:
        python-version: [3.12]
    
    steps:
    - uses: actions/checkout@v3
    
    - name: Set up Python ${{ matrix.python-version }}
      uses: actions/setup-python@v4
      with:
        python-version: ${{ matrix.python-version }}
    
    - name: Install dependencies
      run: |
        python -m pip install --upgrade pip
        pip install -r requirements.txt
        pip install pytest pytest-cov
    
    - name: Run tests
      run: |
        pytest tests/ -v --cov=coral --cov-report=xml
    
    - name: Upload coverage to Codecov
      uses: codecov/codecov-action@v3
      with:
        file: ./coverage.xml
```

### Local CI Script

```bash
#!/bin/bash
# ci_test.sh

set -e

echo "Running Coral TPU test suite..."

# Run unit tests
echo "Running unit tests..."
pytest tests/test_core.py -v

# Run code generation tests
echo "Running code generation tests..."
pytest tests/test_codegen*.py -v

# Run integration tests (if hardware available)
if lsusb | grep -q "Google Inc."; then
    echo "Running integration tests..."
    pytest tests/test_integration.py -v
    
    echo "Running performance tests..."
    pytest tests/test_performance.py -v
else
    echo "Coral TPU not detected, skipping hardware tests"
fi

echo "Test suite completed!"
```

## Test Data Management

### Test Images

```python
# tests/data/test_images.py
import pathlib

TEST_IMAGES = {
    "bird": "detections/bird.jpg",
    "cat": "data/cat.jpg",
    "dog": "data/dog.jpg",
    "car": "data/car.jpg"
}

def get_test_image(name):
    """Get test image path"""
    return TEST_IMAGES.get(name, "detections/bird.jpg")
```

### Test Models

```python
# tests/data/test_models.py
import pathlib

TEST_MODELS = {
    "classifier": "mobilenet_v2_1.0_224_quant_edgetpu.tflite",
    "detector": "ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite",
    "face": "face_detector.tflite"
}

def get_test_model(name):
    """Get test model path"""
    return TEST_MODELS.get(name, "mobilenet_v2_1.0_224_quant_edgetpu.tflite")
```

## Mock Testing

### Hardware Mocking

```python
# tests/mocks/hardware_mock.py
import unittest.mock as mock

class CoralMock:
    """Mock Coral TPU for testing without hardware"""
    
    def __init__(self):
        self.classifier = mock.Mock()
        self.detector = mock.Mock()
        
        # Mock classification results
        self.classifier.classify.return_value = [
            (0.95, 20),  # chickadee
            (0.03, 17),  # background
            (0.02, 14)   # tench
        ]
        
        # Mock detection results
        self.detector.detect.return_value = [
            mock.Mock(cls=20, score=0.98, box=(10, 20, 100, 150))
        ]

@pytest.fixture
def coral_mock():
    """Provide mocked Coral TPU"""
    return CoralMock()
```

## Test Reporting

### HTML Reports

```bash
# Generate HTML report
pytest tests/ --html=report.html --self-contained-html

# Generate coverage report
pytest tests/ --cov=coral --cov-report=html
```

### JUnit XML Reports

```bash
# Generate JUnit XML for CI integration
pytest tests/ --junitxml=junit.xml
```

## Best Practices

### Test Organization

1. **Separate test types**: Unit, integration, performance, hardware
2. **Use fixtures** for common setup
3. **Mock hardware** when possible
4. **Test edge cases** and error conditions
5. **Include performance benchmarks**

### Test Maintenance

1. **Keep tests updated** with code changes
2. **Remove obsolete tests**
3. **Add tests for new features**
4. **Regular test suite review**
5. **Monitor test execution time**

### CI/CD Integration

1. **Run tests on every commit**
2. **Fail builds on test failures**
3. **Generate coverage reports**
4. **Monitor test trends**
5. **Alert on performance regressions**

## Troubleshooting Tests

### Common Issues

1. **Hardware not available**: Use mocks or skip hardware tests
2. **Model files missing**: Download models in CI setup
3. **Permission issues**: Configure USB permissions
4. **Timeout issues**: Increase test timeouts
5. **Memory issues**: Use smaller test datasets

### Debugging Tests

```bash
# Run tests with debug output
pytest tests/ -v -s --log-cli-level=DEBUG

# Run specific test with debugging
pytest tests/test_core.py::TestLLMConfiguration -v -s

# Run tests with pdb
pytest tests/ --pdb
```
