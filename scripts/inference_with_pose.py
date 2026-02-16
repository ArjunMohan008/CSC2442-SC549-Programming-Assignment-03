"""
Inference Script with YOLO Detection + Tracking + MediaPipe Pose
Cricket Player Detection

Usage:
    python inference_with_pose.py --video path/to/video.mp4 --model path/to/best.pt
"""

import cv2
import mediapipe as mp
import numpy as np
import argparse
import os
from pathlib import Path
from ultralytics import YOLO


class CricketPlayerDetector:
    """
    Combined YOLO detection + tracking + MediaPipe pose estimation
    for cricket player analysis (especially wicketkeeper).
    """
    
    def __init__(self, model_path, conf_threshold=0.4, iou_threshold=0.5):
        """
        Initialize detector with YOLO model and MediaPipe pose.
        
        Args:
            model_path: Path to YOLO model weights
            conf_threshold: Detection confidence threshold
            iou_threshold: IoU threshold for NMS
        """
        self.model = YOLO(model_path)
        self.conf = conf_threshold
        self.iou = iou_threshold
        
        # MediaPipe Pose
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Class names
        self.class_names = ['Wicketkeeper', 'Batsman', 'Player']
        self.colors = [(0, 255, 255), (255, 0, 0), (0, 255, 0)]  # Yellow, Blue, Green
        
    def process_frame(self, frame, apply_pose_to_class=0):
        """
        Process single frame with detection, tracking, and pose.
        
        Args:
            frame: Input BGR frame
            apply_pose_to_class: Class index to apply pose estimation (0=wicketkeeper)
            
        Returns:
            annotated: Annotated frame
            detections: List of detection info
        """
        height, width = frame.shape[:2]
        annotated = frame.copy()
        detections = []
        
        # YOLO detection with tracking
        results = self.model.track(
            frame, 
            persist=True, 
            verbose=False,
            conf=self.conf,
            iou=self.iou
        )
        
        if results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = results[0].boxes
            
            for i, box in enumerate(boxes):
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                # Track ID
                track_id = int(box.id[0]) if box.id is not None else i
                
                # Get class info
                color = self.colors[cls % len(self.colors)]
                class_name = self.class_names[cls] if cls < len(self.class_names) else f"Class_{cls}"
                
                # Draw bounding box
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                
                # Label
                label = f"{class_name} #{track_id} {conf:.2f}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(annotated, (x1, y1 - th - 10), (x1 + tw + 5, y1), color, -1)
                cv2.putText(annotated, label, (x1 + 2, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
                
                detection_info = {
                    'class': cls,
                    'class_name': class_name,
                    'track_id': track_id,
                    'confidence': conf,
                    'bbox': (x1, y1, x2, y2),
                    'pose_landmarks': None
                }
                
                # Apply pose estimation to specified class
                if cls == apply_pose_to_class:
                    pose_landmarks = self._apply_pose(
                        frame, annotated, x1, y1, x2, y2, width, height
                    )
                    detection_info['pose_landmarks'] = pose_landmarks
                
                detections.append(detection_info)
        
        return annotated, detections
    
    def _apply_pose(self, frame, annotated, x1, y1, x2, y2, width, height):
        """Apply MediaPipe pose estimation to detected region."""
        pad = 20
        y1_p = max(0, y1 - pad)
        y2_p = min(height, y2 + pad)
        x1_p = max(0, x1 - pad)
        x2_p = min(width, x2 + pad)
        
        person_crop = frame[y1_p:y2_p, x1_p:x2_p]
        
        if person_crop.size == 0:
            return None
        
        rgb_crop = cv2.cvtColor(person_crop, cv2.COLOR_BGR2RGB)
        pose_results = self.pose.process(rgb_crop)
        
        if pose_results.pose_landmarks:
            crop_h, crop_w = person_crop.shape[:2]
            landmarks = pose_results.pose_landmarks.landmark
            
            # Draw landmarks
            for landmark in landmarks:
                if landmark.visibility > 0.5:
                    cx = int(landmark.x * crop_w) + x1_p
                    cy = int(landmark.y * crop_h) + y1_p
                    cv2.circle(annotated, (cx, cy), 4, (0, 0, 255), -1)
            
            # Draw connections
            for connection in self.mp_pose.POSE_CONNECTIONS:
                start_idx, end_idx = connection
                start = landmarks[start_idx]
                end = landmarks[end_idx]
                
                if start.visibility > 0.5 and end.visibility > 0.5:
                    sx = int(start.x * crop_w) + x1_p
                    sy = int(start.y * crop_h) + y1_p
                    ex = int(end.x * crop_w) + x1_p
                    ey = int(end.y * crop_h) + y1_p
                    cv2.line(annotated, (sx, sy), (ex, ey), (255, 0, 255), 2)
            
            return landmarks
        
        return None
    
    def process_video(self, video_path, output_path, apply_pose_to_class=0, show=False):
        """
        Process entire video.
        
        Args:
            video_path: Input video path
            output_path: Output video path
            apply_pose_to_class: Class to apply pose (0=wicketkeeper)
            show: Display frames while processing
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"📹 Processing: {video_path}")
        print(f"   Resolution: {width}x{height}")
        print(f"   FPS: {fps:.1f}")
        print(f"   Total frames: {total_frames}")
        
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        all_detections = []
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            annotated, detections = self.process_frame(frame, apply_pose_to_class)
            all_detections.append({
                'frame': frame_count,
                'detections': detections
            })
            
            out.write(annotated)
            frame_count += 1
            
            if frame_count % 30 == 0:
                progress = frame_count / total_frames * 100
                print(f"   Progress: {progress:.1f}% ({frame_count}/{total_frames})")
            
            if show:
                cv2.imshow('Cricket Player Detection', annotated)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        
        cap.release()
        out.release()
        if show:
            cv2.destroyAllWindows()
        
        print(f"\n✅ Output saved to: {output_path}")
        print(f"   Processed {frame_count} frames")
        
        return all_detections
    
    def close(self):
        """Release resources."""
        self.pose.close()


def main():
    parser = argparse.ArgumentParser(description='Cricket Player Detection with YOLO + MediaPipe')
    parser.add_argument('--video', type=str, required=True,
                        help='Path to input video')
    parser.add_argument('--model', type=str, required=True,
                        help='Path to YOLO model weights')
    parser.add_argument('--output', type=str, default=None,
                        help='Output video path (default: results/output.mp4)')
    parser.add_argument('--conf', type=float, default=0.4,
                        help='Confidence threshold (default: 0.4)')
    parser.add_argument('--iou', type=float, default=0.5,
                        help='IoU threshold (default: 0.5)')
    parser.add_argument('--pose-class', type=int, default=0,
                        help='Class to apply pose (0=wicketkeeper, 1=batsman, 2=player)')
    parser.add_argument('--show', action='store_true',
                        help='Show frames while processing')
    
    args = parser.parse_args()
    
    # Set default output path
    if args.output is None:
        video_name = Path(args.video).stem
        args.output = f"../results/{video_name}_detected.mp4"
    
    # Initialize detector
    detector = CricketPlayerDetector(
        model_path=args.model,
        conf_threshold=args.conf,
        iou_threshold=args.iou
    )
    
    try:
        detector.process_video(
            video_path=args.video,
            output_path=args.output,
            apply_pose_to_class=args.pose_class,
            show=args.show
        )
    finally:
        detector.close()


if __name__ == '__main__':
    main()
