# Real-time Object Detection with Coral TPU
# Detect objects in video streams or webcam feeds
import argparse
import pathlib
import sys
import time
try:
    import cv2
except ImportError:
    raise SystemExit("realtime_detect.py needs OpenCV: pip install .[video]  (opencv-python-headless)")
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import coral_reborn as cr
from coral import model_files

MODEL, LABELS = "ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite", "coco_ssd.txt"

def main():
    ap = argparse.ArgumentParser(description="Real-time object detection with Coral TPU")
    ap.add_argument("--source", default=0, help="Video source (0 for webcam, or video file path)")
    ap.add_argument("--clock", default="max", choices=("high", "max"), help="250 or 500 MHz (default)")
    ap.add_argument("--model", default=MODEL, help="Detection model path")
    ap.add_argument("--labels", default=LABELS, help="Labels file path")
    ap.add_argument("--score-threshold", type=float, default=0.5, help="Minimum confidence score")
    ap.add_argument("--output", help="Output video file (optional)")
    a = ap.parse_args()
    
    # Resolve model and labels paths
    try:
        model = model_files.vision_path(a.model) if a.model in model_files.VISION else pathlib.Path(a.model)
        labels_path = model_files.vision_path(a.labels) if a.labels in model_files.VISION else pathlib.Path(a.labels)
    except FileNotFoundError as e:
        sys.exit(str(e))
    
    labels = cr.read_labels(labels_path)
    
    print(f"Model: {model.name}")
    print(f"Clock: {a.clock}")
    print(f"Score threshold: {a.score_threshold}")
    print("-" * 50)
    
    # Open video source
    if isinstance(a.source, str):
        cap = cv2.VideoCapture(a.source)
    else:
        cap = cv2.VideoCapture(int(a.source))
    
    if not cap.isOpened():
        sys.exit(f"Error: Could not open video source {a.source}")
    
    # Setup output video if requested
    out = None
    if a.output:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out = cv2.VideoWriter(a.output, fourcc, fps, (width, height))
    
    frame_count = 0
    detection_count = 0
    
    with cr.Detector(model, a.clock, score=a.score_threshold) as det:
        print("Starting detection... Press 'q' to quit")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Convert BGR to RGB for Coral
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Detect objects
            st = time.perf_counter()
            detections = det.detect(rgb_frame)
            ms = (time.perf_counter() - st) * 1e3
            
            # Draw detections on frame
            for det_obj in detections:
                detection_count += 1
                x1, y1, x2, y2 = det_obj.box
                score = det_obj.score
                class_id = det_obj.cls
                
                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Draw label
                label = labels[class_id] if class_id < len(labels) else f"class {class_id}"
                text = f"{label}: {score:.2f}"
                cv2.putText(frame, text, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # Add detection info to frame
            info_text = f"Frame: {frame_count} | Detections: {len(detections)} | Time: {ms:.1f}ms"
            cv2.putText(frame, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Display frame
            cv2.imshow('Coral TPU Object Detection', frame)
            
            # Write to output video if requested
            if out:
                out.write(frame)
            
            # Check for quit key
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    # Cleanup
    cap.release()
    if out:
        out.release()
    cv2.destroyAllWindows()
    
    print(f"\nSummary:")
    print(f"  Frames processed: {frame_count}")
    print(f"  Total detections: {detection_count}")
    if frame_count > 0:
        print(f"  Average detections per frame: {detection_count/frame_count:.2f}")

if __name__ == "__main__":
    main()
