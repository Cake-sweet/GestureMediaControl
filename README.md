WORK IN PROGRESS
# GestureVol Engine v2.0

An AI-powered gesture controller for Linux audio using MediaPipe and OpenCV.

## Features
- **Precise Volume Control**: Use the "V-Sign" and pinch to adjust system volume.
- **Media Control**: Open palm to Pause/Play music.
- **Performance Optimized**: Uses non-blocking subprocesses and soft FPS capping.

## Setup
1. Install system dependencies:
   `sudo apt install playerctl xdotool`
2. Install Python dependencies:
   `pip install -r requirements.txt`

## How to Use
Run the engine:
`python engine.py`

- **Volume Mode**: Raise Index and Middle fingers. Pinch Thumb and Index to adjust.
- **Pause/Play**: Show a full open palm.