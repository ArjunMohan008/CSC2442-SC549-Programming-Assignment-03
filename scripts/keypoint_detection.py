"""
Keypoint Detection Script (OpenPose-like)
Player Tracking in Sports Videos

This script implements keypoint detection using MediaPipe Pose,
which provides 33 body landmarks similar to OpenPose.

Usage:
    # Process video
    python keypoint_detection.py --video ../videos/clip1.mp4 --output ../results/keypoints.mp4
    
    # Process image
    python keypoint_detection.py --image ../frames/frame_0001.jpg --output ../results/keypoints.jpg
    
    # Process with YOLO detection first
    python keypoint_detection.py --video ../videos/clip1.mp4 --model ../models/best.pt
"""

import cv2
import argparse
import numpy as np
import mediapipe as mp
from pathlib import Path
from tqdm import tqdm


class KeypointDetector:
    """
    OpenPose-like keypoint detection using MediaPipe Pose.
    Detects 33 body landmarks including:
    - Face: nose, eyes, ears
    - Upper body: shoulders, elbows, wrists
    - Lower body: hips, knees, ankles
    - Hands: wrist landmarks
    - Feet: heel, toe landmarks
    """
    
    # Key landmark indices for sports analysis
    KEYPOINT_NAMES = {
        0: 'nose',
        11: 'left_shoulder', 12: 'right_shoulder',
        13: 'left_elbow', 14: 'right_elbow',
        15: 'left_wrist', 16: 'right_wrist',
        23: 'left_hip', 24: 'right_hip',
        25: 'left_knee', 26: 'right_knee',
        27: 'left_ankle', 28: 'right_ankle'
    }
    
    def __init__(self, static_mode=False, model_complexity=1, 
                 min_detection_confidence=0.5, min_tracking_confidence=0.5):
        """
        Initialize MediaPipe Pose detector.
        
        Args:
            static_mode: True for images, False for video
            model_complexity: 0 (lite), 1 (full), 2 (heavy)
            min_detection_confidence: Detection threshold
            min_tracking_confidence: Tracking threshold
        """
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        self.pose = self.mp_pose.Pose(
            static_image_mode=static_mode,
            model_complexity=model_complexity,
            enable_segmentation=False,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        
        # Custom drawing spec for better visibility
        self.landmark_style = self.mp_drawing.DrawingSpec(
            color=(0, 0, 255), thickness=2, circle_radius=4
        )
        self.connection_style = self.mp_drawing.DrawingSpec(
            color=(255, 0, 255), thickness=2
        )
    
    def detect(self, frame):
        """
        Detect keypoints in a frame.
        
        Args:
            frame: BGR image
            
        Returns:
            landmarks: MediaPipe landmarks object or None
            keypoints: Dict of {name: (x, y, visibility)} for key landmarks
        """
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose.process(rgb_frame)
        
        keypoints = {}
        if results.pose_landmarks:
            h, w = frame.shape[:2]
            for idx, name in self.KEYPOINT_NAMES.items():
                lm = results.pose_landmarks.landmark[idx]
                keypoints[name] = (
                    int(lm.x * w),
                    int(lm.y * h),
                    lm.visibility
                )
        
        return results.pose_landmarks, keypoints
    
    def draw_keypoints(self, frame, landmarks=None, keypoints=None):
        """
        Draw keypoints and skeleton on frame.
        
        Args:
            frame: BGR image
            landmarks: MediaPipe landmarks (if available)
            keypoints: Dict of keypoints (alternative)
            
        Returns:
            annotated: Frame with keypoints drawn
        """
        annotated = frame.copy()
        
        if landmarks:
            # Use MediaPipe's built-in drawing
            self.mp_drawing.draw_landmarks(
                annotated,
                landmarks,
                self.mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=self.landmark_style,
                connection_drawing_spec=self.connection_style
            )
        elif keypoints:
            # Draw from dict
            for name, (x, y, vis) in keypoints.items():
                if vis > 0.5:
                    cv2.circle(annotated, (x, y), 5, (0, 0, 255), -1)
                    cv2.putText(annotated, name, (x + 5, y - 5),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        
        return annotated
    
    def close(self):
        """Release resources."""
        self.pose.close()


def process_image(image_path, output_path, detector):
    """Process a single image for keypoint detection."""
    frame = cv2.imread(str(image_path))
    if frame is None:
        print(f"❌ Could not load image: {image_path}")
        return False
    
    landmarks, keypoints = detector.detect(frame)
    annotated = detector.draw_keypoints(frame, landmarks)
    
    cv2.imwrite(str(output_path), annotated)
    print(f"✅ Saved to: {output_path}")
    
    # Print detected keypoints
    if keypoints:
        print(f"\n📊 Detected {len(keypoints)} keypoints:")
        for name, (x, y, vis) in keypoints.items():
            if vis > 0.5:
                print(f"   {name}: ({x}, {y}) - visibility: {vis:.2f}")
    
    return True


def process_video(video_path, output_path, detector, yolo_model=None):
    """
    Process video for keypoint detection.
    
    Args:
        video_path: Input video
        output_path: Output video
        detector: KeypointDetector instance
        yolo_model: Optional YOLO model for person detection first
    """
    cap = cv2.VideoCapture(str(video_path))
    
    if not cap.isOpened():
        print(f"❌ Could not open video: {video_path}")
        return False
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"📹 Processing: {video_path.name}")
    print(f"   Resolution: {width}x{height}, FPS: {fps:.1f}, Frames: {total_frames}")
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    
    pbar = tqdm(total=total_frames, desc="Processing")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        annotated = frame.copy()
        
        if yolo_model:
            # Use YOLO to detect players first
            results = yolo_model.track(frame, persist=True, verbose=False)
            
            if results[0].boxes is not None:
                for box in results[0].boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cls = int(box.cls[0])
                    conf = float(box.conf[0])
                    track_id = int(box.id[0]) if box.id is not None else 0
                    
                    # Draw detection box
                    color = (0, 255, 255) if cls == 0 else (255, 0, 0)
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                    
                    # Crop and detect keypoints
                    pad = 10
                    y1_p, y2_p = max(0, y1 - pad), min(height, y2 + pad)
                    x1_p, x2_p = max(0, x1 - pad), min(width, x2 + pad)
                    
                    person_crop = frame[y1_p:y2_p, x1_p:x2_p]
                    
                    if person_crop.size > 0:
                        landmarks, _ = detector.detect(person_crop)
                        
                        if landmarks:
                            crop_h, crop_w = person_crop.shape[:2]
                            
                            # Draw keypoints
                            for lm in landmarks.landmark:
                                if lm.visibility > 0.5:
                                    cx = int(lm.x * crop_w) + x1_p
                                    cy = int(lm.y * crop_h) + y1_p
                                    cv2.circle(annotated, (cx, cy), 3, (0, 0, 255), -1)
                            
                            # Draw connections
                            for connection in detector.mp_pose.POSE_CONNECTIONS:
                                start_idx, end_idx = connection
                                start = landmarks.landmark[start_idx]
                                end = landmarks.landmark[end_idx]
                                
                                if start.visibility > 0.5 and end.visibility > 0.5:
                                    sx = int(start.x * crop_w) + x1_p
                                    sy = int(start.y * crop_h) + y1_p
                                    ex = int(end.x * crop_w) + x1_p
                                    ey = int(end.y * crop_h) + y1_p
                                    cv2.line(annotated, (sx, sy), (ex, ey), (255, 0, 255), 2)
        else:
            # Detect keypoints on full frame
            landmarks, _ = detector.detect(frame)
            annotated = detector.draw_keypoints(frame, landmarks)
        
        out.write(annotated)
        pbar.update(1)
    
    pbar.close()
    cap.release()
    out.release()
    
    print(f"\n✅ Output saved to: {output_path}")
    return True


def main():
    parser = argparse.ArgumentParser(description='OpenPose-like Keypoint Detection')
    parser.add_argument('--video', type=str, help='Input video path')
    parser.add_argument('--image', type=str, help='Input image path')
    parser.add_argument('--output', type=str, default=None, help='Output path')
    parser.add_argument('--model', type=str, default=None,
                        help='YOLO model path (for person detection first)')
    parser.add_argument('--complexity', type=int, default=1, choices=[0, 1, 2],
                        help='Model complexity: 0=lite, 1=full, 2=heavy')
    parser.add_argument('--conf', type=float, default=0.5,
                        help='Detection confidence threshold')
    
    args = parser.parse_args()
    
    if not args.video and not args.image:
        parser.error("Either --video or --image must be specified")
    
    print("=" * 60)
    print("SC549: Keypoint Detection (OpenPose-like)")
    print("=" * 60)
    
    # Initialize detector
    is_video = args.video is not None
    detector = KeypointDetector(
        static_mode=not is_video,
        model_complexity=args.complexity,
        min_detection_confidence=args.conf
    )
    print(f"✅ MediaPipe Pose initialized (complexity: {args.complexity})")
    print(f"   Detecting 33 body landmarks")
    
    # Load YOLO model if specified
    yolo_model = None
    if args.model:
        from ultralytics import YOLO
        yolo_model = YOLO(args.model)
        print(f"✅ YOLO model loaded: {args.model}")
    
    try:
        if args.video:
            video_path = Path(args.video)
            output_path = Path(args.output) if args.output else video_path.parent / f"{video_path.stem}_keypoints.mp4"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            process_video(video_path, output_path, detector, yolo_model)
        else:
            image_path = Path(args.image)
            output_path = Path(args.output) if args.output else image_path.parent / f"{image_path.stem}_keypoints.jpg"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            process_image(image_path, output_path, detector)
    finally:
        detector.close()


if __name__ == '__main__':
    main()
