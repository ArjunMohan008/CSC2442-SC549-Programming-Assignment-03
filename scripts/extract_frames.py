"""
Frame Extraction Script for YOLO Training Dataset
Cricket Player Detection

This script extracts frames from video clips of Dhoni stumping for manual labeling.
Target: 100-300 frames for fine-tuning YOLO on cricket-specific data.
"""

import cv2
import os
import argparse
from pathlib import Path


def extract_frames(video_paths, output_dir, frame_skip=3, max_frames_per_video=100):
    """
    Extract frames from videos for labeling.
    
    Args:
        video_paths: List of video file paths
        output_dir: Directory to save extracted frames
        frame_skip: Extract every nth frame (higher = less duplicates)
        max_frames_per_video: Maximum frames to extract per video
    """
    os.makedirs(output_dir, exist_ok=True)
    
    total_count = 0
    
    for vid_path in video_paths:
        if not os.path.exists(vid_path):
            print(f"⚠️  Video not found: {vid_path}")
            continue
            
        print(f"📹 Processing: {vid_path}")
        cap = cv2.VideoCapture(vid_path)
        
        if not cap.isOpened():
            print(f"❌ Could not open: {vid_path}")
            continue
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"   FPS: {fps:.1f}, Total frames: {total_frames}")
        
        vid_name = Path(vid_path).stem
        extracted = 0
        frame_idx = 0
        
        while cap.isOpened() and extracted < max_frames_per_video:
            ret, frame = cap.read()
            if not ret:
                break
                
            if frame_idx % frame_skip == 0:
                # Check if frame is not too dark or blurry
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                brightness = gray.mean()
                laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
                
                # Skip very dark or very blurry frames
                if brightness > 30 and laplacian_var > 50:
                    filename = f"{vid_name}_frame_{total_count:04d}.jpg"
                    filepath = os.path.join(output_dir, filename)
                    cv2.imwrite(filepath, frame)
                    extracted += 1
                    total_count += 1
                    
            frame_idx += 1
        
        cap.release()
        print(f"   ✅ Extracted {extracted} frames")
    
    print(f"\n🎉 Total frames extracted: {total_count}")
    print(f"📁 Saved to: {output_dir}")
    return total_count


def main():
    parser = argparse.ArgumentParser(description='Extract frames from videos for YOLO labeling')
    parser.add_argument('--videos_dir', type=str, default='../videos',
                        help='Directory containing video files')
    parser.add_argument('--output_dir', type=str, default='../frames',
                        help='Output directory for frames')
    parser.add_argument('--frame_skip', type=int, default=3,
                        help='Extract every nth frame (default: 3)')
    parser.add_argument('--max_per_video', type=int, default=50,
                        help='Max frames per video (default: 50)')
    parser.add_argument('--extensions', type=str, default='mp4,avi,mov,mkv',
                        help='Video file extensions to look for')
    
    args = parser.parse_args()
    
    # Find all video files
    video_dir = Path(args.videos_dir)
    extensions = args.extensions.split(',')
    video_paths = []
    
    for ext in extensions:
        video_paths.extend(video_dir.glob(f'*.{ext}'))
        video_paths.extend(video_dir.glob(f'*.{ext.upper()}'))
    
    if not video_paths:
        print(f"❌ No videos found in {args.videos_dir}")
        print(f"   Looking for extensions: {extensions}")
        print("\n📌 Please add your Dhoni stumping clips to the 'videos/' folder first!")
        return
    
    print(f"🎬 Found {len(video_paths)} video(s)")
    for v in video_paths:
        print(f"   - {v.name}")
    print()
    
    extract_frames(
        video_paths=[str(v) for v in video_paths],
        output_dir=args.output_dir,
        frame_skip=args.frame_skip,
        max_frames_per_video=args.max_per_video
    )


if __name__ == '__main__':
    main()
