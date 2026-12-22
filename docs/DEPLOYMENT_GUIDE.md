# Coral TPU Deployment Guide

## Overview

This guide covers deploying Coral TPU applications in various environments, from development to production.

## Deployment Options

### 1. Local Development

#### Environment Setup

```bash
# Clone repository
git clone https://github.com/duan78/CoralTPU-Reborn.git
cd CoralTPU-Reborn

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# or
.venv\Scripts\activate     # Windows

# Install dependencies
pip install -e .

# Verify installation
python -c "import coral_reborn; print('Installation successful')"
```

#### Development Workflow

```bash
# Run tests
pytest tests/ -v

# Run examples
python examples/classify.py detections/bird.jpg --clock max

# Start development server
python examples/web.py --port 8463
```

### 2. Docker Deployment

#### Dockerfile

```dockerfile
FROM python:3.12-slim

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libusb-1.0-0-dev \
    libglib2.0-0 \
    libgl1-mesa-glx \
    libgstreamer1.0-0 \
    gstreamer1.0-plugins-base \
    gstreamer1.0-plugins-good \
    gstreamer1.0-plugins-bad \
    gstreamer1.0-plugins-ugly \
    gstreamer1.0-libav \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Install the package
RUN pip install -e .

# Expose port for web interface
EXPOSE 8463

# Run the application
CMD ["python", "examples/web.py", "--port", "8463"]
```

#### Docker Compose

```yaml
version: '3.8'

services:
  coral-tpu:
    build: .
    ports:
      - "8463:8463"
    devices:
      - "/dev/bus/usb:/dev/bus/usb"
    privileged: true
    environment:
      - PYTHONUNBUFFERED=1
    volumes:
      - ./models:/app/models
      - ./data:/app/data
```

#### Build and Run

```bash
# Build the image
docker build -t coral-tpu-app .

# Run with USB access
docker run --privileged \
  --device /dev/bus/usb \
  -p 8463:8463 \
  -v $(pwd)/models:/app/models \
  coral-tpu-app
```

### 3. Kubernetes Deployment

#### Deployment YAML

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: coral-tpu-deployment
spec:
  replicas: 1
  selector:
    matchLabels:
      app: coral-tpu
  template:
    metadata:
      labels:
        app: coral-tpu
    spec:
      containers:
      - name: coral-tpu
        image: coral-tpu-app:latest
        ports:
        - containerPort: 8463
        resources:
          limits:
            memory: "2Gi"
            cpu: "1000m"
          requests:
            memory: "1Gi"
            cpu: "500m"
        volumeMounts:
        - name: models-volume
          mountPath: /app/models
        - name: data-volume
          mountPath: /app/data
      volumes:
      - name: models-volume
        persistentVolumeClaim:
          claimName: models-pvc
      - name: data-volume
        persistentVolumeClaim:
          claimName: data-pvc
```

#### Service YAML

```yaml
apiVersion: v1
kind: Service
metadata:
  name: coral-tpu-service
spec:
  selector:
    app: coral-tpu
  ports:
    - protocol: TCP
      port: 80
      targetPort: 8463
  type: LoadBalancer
```

### 4. Cloud Deployment

#### AWS EC2

```bash
# Launch instance with USB support
aws ec2 run-instances \
  --image-id ami-0c55b159cbfafe1f0 \
  --instance-type t3.medium \
  --key-name your-key-pair \
  --security-groups coral-tpu-sg \
  --user-data file://user-data.sh

# User data script
#!/bin/bash
yum update -y
yum install -y git python3 python3-pip docker
pip3 install -r requirements.txt
```

#### Google Cloud Platform

```bash
# Create instance with USB support
gcloud compute instances create coral-tpu-instance \
  --zone=us-central1-a \
  --machine-type=n1-standard-2 \
  --image-family=ubuntu-2004-lts \
  --image-project=ubuntu-os-cloud \
  --boot-disk-size=50GB \
  --scopes=cloud-platform
```

#### Azure

```bash
# Create VM with USB support
az vm create \
  --resource-group myResourceGroup \
  --name coral-tpu-vm \
  --image UbuntuLTS \
  --admin-username azureuser \
  --generate-ssh-keys
```

### 5. Edge Deployment

#### Raspberry Pi

```bash
# Install dependencies
sudo apt-get update
sudo apt-get install -y python3-pip python3-dev libusb-1.0-0-dev

# Clone repository
git clone https://github.com/duan78/CoralTPU-Reborn.git
cd CoralTPU-Reborn

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run application
python examples/classify.py detections/bird.jpg --clock high
```

#### NVIDIA Jetson

```bash
# Install dependencies
sudo apt-get update
sudo apt-get install -y python3-pip python3-dev libusb-1.0-0-dev

# Clone repository
git clone https://github.com/duan78/CoralTPU-Reborn.git
cd CoralTPU-Reborn

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run application
python examples/classify.py detections/bird.jpg --clock max
```

## Production Configuration

### Environment Variables

```bash
# Model paths
CORAL_MODEL_PATH=/app/models
CORAL_LABELS_PATH=/app/labels

# Performance settings
CORAL_CLOCK_SPEED=max
CORAL_BATCH_SIZE=4

# Logging
CORAL_LOG_LEVEL=INFO
CORAL_LOG_FILE=/var/log/coral-tpu.log

# Web interface
CORAL_WEB_PORT=8463
CORAL_WEB_HOST=0.0.0.0
```

### Configuration File

```yaml
# config.yaml
coral:
  model_path: /app/models
  labels_path: /app/labels
  clock_speed: max
  batch_size: 4
  
web:
  host: 0.0.0.0
  port: 8463
  
logging:
  level: INFO
  file: /var/log/coral-tpu.log
  
performance:
  enable_monitoring: true
  max_concurrent_requests: 10
```

### Monitoring Setup

#### Prometheus Configuration

```yaml
# prometheus.yml
global:
  scrape_interval: 15s

scrape_configs:
  - job_name: 'coral-tpu'
    static_configs:
      - targets: ['coral-tpu-service:8463']
    metrics_path: /metrics
```

#### Grafana Dashboard

```json
{
  "dashboard": {
    "title": "Coral TPU Monitoring",
    "panels": [
      {
        "title": "Inference Latency",
        "type": "graph",
        "targets": [
          {
            "expr": "coral_inference_latency_seconds",
            "legendFormat": "Latency"
          }
        ]
      },
      {
        "title": "Throughput",
        "type": "graph",
        "targets": [
          {
            "expr": "rate(coral_inferences_total[5m])",
            "legendFormat": "Inferences/sec"
          }
        ]
      }
    ]
  }
}
```

## Security Considerations

### Network Security

```bash
# Configure firewall
sudo ufw allow 8463/tcp
sudo ufw enable

# Use reverse proxy (nginx)
sudo apt-get install nginx
sudo nano /etc/nginx/sites-available/coral-tpu
```

### Nginx Configuration

```nginx
server {
    listen 80;
    server_name your-domain.com;
    
    location / {
        proxy_pass http://localhost:8463;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }
}
```

### SSL/TLS Setup

```bash
# Install certbot
sudo apt-get install certbot python3-certbot-nginx

# Obtain certificate
sudo certbot --nginx -d your-domain.com

# Auto-renewal
sudo certbot renew --dry-run
```

## Scaling Strategies

### Horizontal Scaling

```yaml
# Kubernetes HPA
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: coral-tpu-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: coral-tpu-deployment
  minReplicas: 1
  maxReplicas: 10
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70
```

### Load Balancing

```nginx
# Nginx load balancing
upstream coral_backend {
    server coral-tpu-1:8463;
    server coral-tpu-2:8463;
    server coral-tpu-3:8463;
}

server {
    listen 80;
    
    location / {
        proxy_pass http://coral_backend;
    }
}
```

## Backup and Recovery

### Data Backup

```bash
# Backup models and data
tar -czf coral-backup-$(date +%Y%m%d).tar.gz \
  /app/models \
  /app/data \
  /app/config.yaml

# Upload to cloud storage
aws s3 cp coral-backup-$(date +%Y%m%d).tar.gz s3://your-bucket/
```

### Recovery Script

```bash
#!/bin/bash
# recovery.sh

# Download backup
aws s3 cp s3://your-bucket/coral-backup-latest.tar.gz .

# Extract backup
tar -xzf coral-backup-*.tar.gz

# Restart services
systemctl restart coral-tpu-service
```

## Monitoring and Alerting

### Health Checks

```python
# health_check.py
from fastapi import FastAPI
import psutil
import coral_reborn as cr

app = FastAPI()

@app.get("/health")
async def health_check():
    try:
        # Check TPU availability
        clf = cr.Classifier("model.tflite", "max")
        
        # Check system resources
        cpu_usage = psutil.cpu_percent()
        memory_usage = psutil.virtual_memory().percent
        
        return {
            "status": "healthy",
            "tpu_available": True,
            "cpu_usage": cpu_usage,
            "memory_usage": memory_usage
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "error": str(e)
        }
```

### Alerting Configuration

```yaml
# alerting.yml
groups:
  - name: coral-tpu
    rules:
      - alert: CoralTPULowThroughput
        expr: rate(coral_inferences_total[5m]) < 10
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: "Low throughput detected"
          
      - alert: CoralTPUHighLatency
        expr: coral_inference_latency_seconds > 1
        for: 2m
        labels:
          severity: critical
        annotations:
          summary: "High latency detected"
```

## Performance Optimization

### Caching Strategy

```python
# cache.py
import redis
import json

class CoralCache:
    def __init__(self, redis_url="redis://localhost:6379"):
        self.redis = redis.from_url(redis_url)
    
    def get_classification(self, image_hash):
        cached = self.redis.get(f"classification:{image_hash}")
        return json.loads(cached) if cached else None
    
    def set_classification(self, image_hash, result):
        self.redis.setex(
            f"classification:{image_hash}",
            3600,  # 1 hour TTL
            json.dumps(result)
        )
```

### Connection Pooling

```python
# pool.py
from concurrent.futures import ThreadPoolExecutor
import coral_reborn as cr

class CoralPool:
    def __init__(self, model_path, clock="max", max_workers=4):
        self.model_path = model_path
        self.clock = clock
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        self.classifiers = []
    
    def get_classifier(self):
        if len(self.classifiers) < self.executor._max_workers:
            clf = cr.Classifier(self.model_path, self.clock)
            self.classifiers.append(clf)
            return clf
        else:
            # Wait for available classifier
            return None
    
    def classify(self, image):
        clf = self.get_classifier()
        if clf:
            return clf.classify(image)
        else:
            raise RuntimeError("No classifiers available")
```

## Troubleshooting Deployment Issues

### Common Deployment Problems

1. **USB permissions in containers**
   ```bash
   # Add user to dialout group
   sudo usermod -a -G dialout $USER
   
   # Or run container with --privileged
   docker run --privileged ...
   ```

2. **Model loading in production**
   ```python
   # Verify model paths
   import pathlib
   
   def check_model_paths():
       model_path = pathlib.Path("/app/models/model.tflite")
       if not model_path.exists():
           raise FileNotFoundError(f"Model not found: {model_path}")
   ```

3. **Resource limits**
   ```yaml
   # Kubernetes resource limits
   resources:
     limits:
       memory: "2Gi"
       cpu: "1000m"
     requests:
       memory: "1Gi"
       cpu: "500m"
   ```

## Best Practices

1. **Use containerization** for consistent environments
2. **Implement health checks** and monitoring
3. **Set up automated backups**
4. **Use load balancing** for high availability
5. **Monitor performance metrics**
6. **Implement proper error handling**
7. **Use environment variables** for configuration
8. **Regular security updates**
