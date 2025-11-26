#!/usr/bin/env python3
"""
Enhanced Bird Detection Script for Jetson Orin Nano
Supports: USB/CSI cameras, video files, RTSP streams, HTTP streams
"""

import onnxruntime as ort
import numpy as np
import cv2
import time
import os
from collections import deque

class BirdDetectorRealtime:
    def __init__(self, model_path="efficientnet_b7_backyard_feeder_birds.onnx", 
                 labels_path=None, confidence_threshold=0.5):
        """
        Initialize real-time bird detector
        
        Args:
            model_path: Path to ONNX model file
            labels_path: Path to labels file
            confidence_threshold: Confidence threshold for detection
        """
        print(f"Loading model: {model_path}")
        
        # Set ONNX Runtime with CUDA optimization for Orin Nano
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        
        # Optimize for Orin Nano - enable CUDA graph and other optimizations
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        
        self.session = ort.InferenceSession(model_path, sess_options, providers=providers)
        
        print(f"Active providers: {self.session.get_providers()}")
        
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.confidence_threshold = confidence_threshold
        
        # Load labels
        self.labels = self._load_labels(labels_path)
        
        # FPS calculation
        self.fps_queue = deque(maxlen=30)
        
        # Detection history for logging
        self.detection_history = []
        
        print("Model loaded successfully!")
    
    def _load_labels(self, labels_path):
        """Load labels from file"""
        if labels_path:
            try:
                with open(labels_path, 'r') as f:
                    return [line.strip() for line in f.readlines()]
            except Exception as e:
                print(f"Cannot load labels file: {e}")
        return None
    
    def preprocess_frame(self, frame):
        """
        Preprocess video frame
        
        Args:
            frame: OpenCV BGR format image
            
        Returns:
            Preprocessed image array
        """
        # Convert to RGB
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Resize
        img = cv2.resize(img, (600, 600))
        
        # Normalize and convert format
        x = img.astype(np.float32) / 255.0
        x = np.transpose(x, (2, 0, 1))[np.newaxis, :]
        
        return x
    
    def predict_frame(self, frame):
        """
        Run inference on video frame
        
        Args:
            frame: OpenCV BGR format image
            
        Returns:
            Predicted class index, confidence, and inference time
        """
        # Preprocess
        x = self.preprocess_frame(frame)
        
        # Inference
        start_time = time.time()
        outputs = self.session.run([self.output_name], {self.input_name: x})
        inference_time = time.time() - start_time
        
        # Get prediction results
        pred_probs = outputs[0][0]
        pred_idx = np.argmax(pred_probs)
        confidence = pred_probs[pred_idx]
        
        return pred_idx, confidence, inference_time
    
    def draw_results(self, frame, pred_idx, confidence, inference_time, fps, frame_number=None):
        """
        Draw results on image
        
        Args:
            frame: Original image
            pred_idx: Predicted class index
            confidence: Confidence score
            inference_time: Inference time
            fps: Current FPS
            frame_number: Current frame number (for video files)
            
        Returns:
            Image with drawn results
        """
        h, w = frame.shape[:2]
        
        # Draw semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (w-10, 180), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
        
        # Display FPS
        cv2.putText(frame, f"FPS: {fps:.1f}", (20, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Display inference time
        cv2.putText(frame, f"Inference: {inference_time*1000:.1f}ms", (20, 75),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        # Display frame number if available
        if frame_number is not None:
            cv2.putText(frame, f"Frame: {frame_number}", (20, 165),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
        
        # Display prediction result
        if confidence >= self.confidence_threshold:
            label = self.labels[pred_idx] if self.labels and pred_idx < len(self.labels) else f"Class {pred_idx}"
            text = f"{label}: {confidence*100:.1f}%"
            cv2.putText(frame, text, (20, 110),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Log detection
            timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
            self.detection_history.append({
                'timestamp': timestamp,
                'frame': frame_number,
                'label': label,
                'confidence': confidence
            })
        else:
            cv2.putText(frame, "No bird detected", (20, 110),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Draw confidence bar
        bar_width = int((w - 40) * confidence)
        cv2.rectangle(frame, (20, 130), (20 + bar_width, 145), (0, 255, 0), -1)
        cv2.rectangle(frame, (20, 130), (w - 20, 145), (255, 255, 255), 2)
        
        # Display threshold
        cv2.putText(frame, f"Threshold: {self.confidence_threshold:.2f}", (w-200, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return frame
    
    def open_video_source(self, source, use_csi=False, resolution=(1280, 720)):
        """
        Open video source (camera, file, or stream)
        
        Args:
            source: Video source
                - Integer (0, 1, 2, ...): USB camera device ID
                - "csi" or use_csi=True: CSI camera
                - File path: Local video file (e.g., "video.mp4")
                - RTSP URL: Network camera (e.g., "rtsp://192.168.1.100:554/stream")
                - HTTP URL: HTTP video stream
            use_csi: Force use of CSI camera
            resolution: Camera resolution (width, height)
            
        Returns:
            cv2.VideoCapture object
        """
        cap = None
        source_type = "unknown"
        
        # CSI Camera
        if use_csi or (isinstance(source, str) and source.lower() == "csi"):
            source_type = "CSI Camera"
            gst_str = (
                f"nvarguscamerasrc ! "
                f"video/x-raw(memory:NVMM), width={resolution[0]}, height={resolution[1]}, "
                f"format=NV12, framerate=30/1 ! "
                f"nvvidconv flip-method=0 ! "
                f"video/x-raw, width=640, height=480, format=BGRx ! "
                f"videoconvert ! "
                f"video/x-raw, format=BGR ! appsink"
            )
            cap = cv2.VideoCapture(gst_str, cv2.CAP_GSTREAMER)
        
        # USB Camera (device ID)
        elif isinstance(source, int):
            source_type = f"USB Camera {source}"
            cap = cv2.VideoCapture(source)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, resolution[0])
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, resolution[1])
                cap.set(cv2.CAP_PROP_FPS, 30)
        
        # RTSP Stream
        elif isinstance(source, str) and source.startswith("rtsp://"):
            source_type = "RTSP Stream"
            cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
        
        # HTTP Stream
        elif isinstance(source, str) and (source.startswith("http://") or source.startswith("https://")):
            source_type = "HTTP Stream"
            cap = cv2.VideoCapture(source)
        
        # Video File
        elif isinstance(source, str) and os.path.isfile(source):
            source_type = "Video File"
            cap = cv2.VideoCapture(source)
            if cap.isOpened():
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = cap.get(cv2.CAP_PROP_FPS)
                print(f"Video info: {total_frames} frames, {fps:.2f} FPS")
        
        else:
            print(f"ERROR: Unknown or invalid source: {source}")
            return None, source_type
        
        if cap is None or not cap.isOpened():
            print(f"ERROR: Cannot open {source_type}")
            return None, source_type
        
        print(f"Successfully opened: {source_type}")
        return cap, source_type
    
    def run(self, source=0, use_csi=False, resolution=(1280, 720), 
            output_video=None, save_detections=False):
        """
        Run bird detection
        
        Args:
            source: Video source (camera ID, file path, or stream URL)
            use_csi: Whether to use CSI camera
            resolution: Camera resolution (width, height)
            output_video: Path to save output video (optional)
            save_detections: Whether to save detection log to CSV
        """
        # Open video source
        cap, source_type = self.open_video_source(source, use_csi, resolution)
        
        if cap is None:
            return
        
        # Get video properties
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        source_fps = cap.get(cv2.CAP_PROP_FPS)
        
        print(f"Frame size: {frame_width}x{frame_height}")
        print(f"Source FPS: {source_fps:.2f}")
        
        # Setup video writer if output is requested
        video_writer = None
        if output_video:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_writer = cv2.VideoWriter(output_video, fourcc, 20.0, 
                                         (frame_width, frame_height))
            print(f"Recording to: {output_video}")
        
        print("\nControls:")
        print("  'q' - Quit")
        print("  's' - Save current frame")
        print("  '+' - Increase confidence threshold")
        print("  '-' - Decrease confidence threshold")
        print("  'r' - Start/stop recording (if not already recording)")
        print("  'p' - Pause/resume")
        
        frame_count = 0
        saved_count = 0
        paused = False
        is_video_file = source_type == "Video File"
        
        try:
            while True:
                if not paused:
                    # Read frame
                    ret, frame = cap.read()
                    if not ret:
                        if is_video_file:
                            print("End of video file")
                        else:
                            print("Cannot read frame")
                        break
                    
                    frame_count += 1
                    
                    # Inference
                    start_time = time.time()
                    pred_idx, confidence, inference_time = self.predict_frame(frame)
                    total_time = time.time() - start_time
                    
                    # Calculate FPS
                    self.fps_queue.append(1.0 / total_time if total_time > 0 else 0)
                    fps = np.mean(self.fps_queue)
                    
                    # Draw results
                    frame = self.draw_results(frame, pred_idx, confidence, 
                                            inference_time, fps, frame_count)
                    
                    # Write to output video if recording
                    if video_writer:
                        video_writer.write(frame)
                
                # Display
                cv2.imshow(f'Bird Detection - {source_type}', frame)
                
                # Keyboard controls
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    break
                    
                elif key == ord('s'):
                    filename = f"bird_capture_{saved_count:04d}.jpg"
                    cv2.imwrite(filename, frame)
                    print(f"Saved image: {filename}")
                    saved_count += 1
                    
                elif key == ord('+') or key == ord('='):
                    self.confidence_threshold = min(1.0, self.confidence_threshold + 0.05)
                    print(f"Threshold increased to: {self.confidence_threshold:.2f}")
                    
                elif key == ord('-') or key == ord('_'):
                    self.confidence_threshold = max(0.0, self.confidence_threshold - 0.05)
                    print(f"Threshold decreased to: {self.confidence_threshold:.2f}")
                    
                elif key == ord('p'):
                    paused = not paused
                    status = "PAUSED" if paused else "RESUMED"
                    print(f"{status}")
                    
                elif key == ord('r') and not output_video:
                    if video_writer is None:
                        # Start recording
                        timestamp = time.strftime("%Y%m%d_%H%M%S")
                        output_video = f"recording_{timestamp}.mp4"
                        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                        video_writer = cv2.VideoWriter(output_video, fourcc, 20.0,
                                                      (frame_width, frame_height))
                        print(f"Started recording to: {output_video}")
                    else:
                        # Stop recording
                        video_writer.release()
                        video_writer = None
                        print(f"Stopped recording")
                        output_video = None
                
        finally:
            cap.release()
            if video_writer:
                video_writer.release()
            cv2.destroyAllWindows()
            
            # Print statistics
            print("\n" + "="*60)
            print("Session Statistics")
            print("="*60)
            print(f"Total frames processed: {frame_count}")
            print(f"Images saved: {saved_count}")
            if len(self.fps_queue) > 0:
                print(f"Average FPS: {np.mean(self.fps_queue):.2f}")
            
            # Save detection history if requested
            if save_detections and self.detection_history:
                csv_file = f"detections_{time.strftime('%Y%m%d_%H%M%S')}.csv"
                with open(csv_file, 'w') as f:
                    f.write("Timestamp,Frame,Species,Confidence\n")
                    for det in self.detection_history:
                        f.write(f"{det['timestamp']},{det['frame']},{det['label']},{det['confidence']:.4f}\n")
                print(f"Detection log saved: {csv_file}")
                print(f"Total detections: {len(self.detection_history)}")

def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Bird Detection System for Jetson Orin Nano - Supports cameras, videos, and streams',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # USB camera (default)
  python3 %(prog)s
  
  # USB camera with specific ID
  python3 %(prog)s --source 1
  
  # CSI camera
  python3 %(prog)s --csi
  
  # Video file
  python3 %(prog)s --source video.mp4
  
  # RTSP stream
  python3 %(prog)s --source rtsp://192.168.1.100:554/stream
  
  # HTTP stream
  python3 %(prog)s --source http://example.com/stream.mjpg
  
  # Record output
  python3 %(prog)s --source video.mp4 --output result.mp4
  
  # Save detection log
  python3 %(prog)s --source 0 --save-detections
        """
    )
    
    parser.add_argument('--model', default='efficientnet_b7_backyard_feeder_birds.onnx',
                       help='Path to ONNX model')
    parser.add_argument('--labels', default='labels.txt',
                       help='Path to labels file')
    parser.add_argument('--source', default=0,
                       help='Video source: camera ID (0,1,2), video file path, or stream URL')
    parser.add_argument('--csi', action='store_true',
                       help='Use CSI camera (Jetson native)')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='Confidence threshold (0.0-1.0)')
    parser.add_argument('--resolution', type=str, default='1280x720',
                       help='Camera resolution (e.g., 1920x1080, 1280x720)')
    parser.add_argument('--output', type=str,
                       help='Output video file path (e.g., output.mp4)')
    parser.add_argument('--save-detections', action='store_true',
                       help='Save detection log to CSV file')
    
    args = parser.parse_args()
    
    # Parse source
    source = args.source
    try:
        source = int(source)  # Try to convert to int for camera ID
    except ValueError:
        pass  # Keep as string for file/stream
    
    # Parse resolution
    width, height = map(int, args.resolution.split('x'))
    
    # Create detector
    detector = BirdDetectorRealtime(
        model_path=args.model,
        labels_path=args.labels,
        confidence_threshold=args.threshold
    )
    
    # Run detection
    detector.run(
        source=source,
        use_csi=args.csi,
        resolution=(width, height),
        output_video=args.output,
        save_detections=args.save_detections
    )

if __name__ == "__main__":
    main()