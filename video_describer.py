"""
Video Describer - Records 10-second video clips from webcam,
uploads them to Gemini 2.5 Flash, and prints a description.

Setup:
    pip install google-genai opencv-python python-dotenv

Run:
    python video_describer.py
    python video_describer.py --mode screen   # to capture screen instead
"""

import os
import sys
import time
import tempfile
import argparse
from datetime import datetime

import cv2
import mss
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

# ── Configuration ──────────────────────────────────────────────────
RECORD_DURATION = 10  # seconds per clip
FPS = 15              # frames per second for recording
MODEL = "gemini-2.5-flash"
PROMPT = (
    "Describe in detail what is happening in this video. "
    "Include any visible actions, objects, people, text, and context."
)

# ── Gemini client ──────────────────────────────────────────────────
API_KEY = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
if not API_KEY:
    print("❌ Set GOOGLE_API_KEY or GEMINI_API_KEY in your .env file.")
    sys.exit(1)

client = genai.Client(api_key=API_KEY)


def record_camera_clip(duration: int, fps: int, path: str) -> bool:
    """Record a clip from the default webcam and save as mp4."""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Could not open webcam.")
        return False

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, fps, (width, height))

    total_frames = duration * fps
    print(f"🎥 Recording {duration}s from camera ({total_frames} frames @ {fps}fps)...")

    for i in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            print("⚠️  Frame capture failed, stopping early.")
            break
        writer.write(frame)
        # Show a live preview window
        cv2.imshow("Recording... (press Q to abort)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("⏹️  Recording aborted by user.")
            break
        time.sleep(1 / fps)

    writer.release()
    cap.release()
    cv2.destroyAllWindows()
    return True


def record_screen_clip(duration: int, fps: int, path: str) -> bool:
    """Record a clip from the screen and save as mp4."""
    sct = mss.mss()
    monitor = sct.monitors[0]  # full virtual screen

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        path, fourcc, fps, (monitor["width"], monitor["height"])
    )

    total_frames = duration * fps
    print(f"🖥️  Recording {duration}s of screen ({total_frames} frames @ {fps}fps)...")

    for i in range(total_frames):
        img = np.array(sct.grab(monitor))
        # mss returns BGRA, OpenCV VideoWriter expects BGR
        frame = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        writer.write(frame)
        time.sleep(1 / fps)

    writer.release()
    return True


def describe_video(video_path: str) -> str:
    """Upload video to Gemini Files API and get a description."""
    file_size_mb = os.path.getsize(video_path) / (1024 * 1024)
    print(f"📤 Uploading {file_size_mb:.1f} MB video to Gemini...")

    # Upload file via Files API
    uploaded_file = client.files.upload(file=video_path)
    print(f"✅ Uploaded: {uploaded_file.name}  (state: {uploaded_file.state})")

    # Wait for file to become ACTIVE (processing can take a few seconds)
    while uploaded_file.state.name == "PROCESSING":
        print("⏳ Waiting for video processing...")
        time.sleep(2)
        uploaded_file = client.files.get(name=uploaded_file.name)

    if uploaded_file.state.name == "FAILED":
        print(f"❌ File processing failed: {uploaded_file.state}")
        return "Error: Video processing failed on the server."

    # Generate content
    print(f"🤖 Asking {MODEL} to describe the video...")
    response = client.models.generate_content(
        model=MODEL,
        contents=[uploaded_file, PROMPT],
    )

    # Cleanup uploaded file
    try:
        client.files.delete(name=uploaded_file.name)
    except Exception:
        pass

    return response.text


def main():
    parser = argparse.ArgumentParser(description="Record & Describe video with Gemini")
    parser.add_argument(
        "--mode",
        type=str,
        default="camera",
        choices=["camera", "screen"],
        help="Video source: 'camera' (default) or 'screen'",
    )
    parser.add_argument(
        "--loops",
        type=int,
        default=0,
        help="Number of clips to record (0 = infinite until Ctrl+C)",
    )
    args = parser.parse_args()

    clip_number = 0
    print("=" * 60)
    print("  📹 Video Describer — Gemini 2.5 Flash")
    print(f"  Mode: {args.mode} | Clip length: {RECORD_DURATION}s")
    print(f"  Press Ctrl+C to stop")
    print("=" * 60)

    try:
        while True:
            clip_number += 1
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            tmp_path = os.path.join(tempfile.gettempdir(), f"clip_{timestamp}.mp4")

            print(f"\n{'─' * 60}")
            print(f"  Clip #{clip_number} — {datetime.now().strftime('%H:%M:%S')}")
            print(f"{'─' * 60}")

            # Record
            if args.mode == "camera":
                success = record_camera_clip(RECORD_DURATION, FPS, tmp_path)
            else:
                success = record_screen_clip(RECORD_DURATION, FPS, tmp_path)

            if not success:
                print("⚠️  Recording failed, retrying in 5s...")
                time.sleep(5)
                continue

            # Describe
            try:
                description = describe_video(tmp_path)
                print(f"\n📝 Description:\n{description}\n")
            except Exception as e:
                print(f"❌ Gemini API error: {e}")

            # Cleanup temp file
            try:
                os.remove(tmp_path)
            except OSError:
                pass

            # Check loop limit
            if args.loops > 0 and clip_number >= args.loops:
                print("✅ Reached clip limit, exiting.")
                break

    except KeyboardInterrupt:
        print("\n\n👋 Stopped by user. Goodbye!")


if __name__ == "__main__":
    main()
