WAVE: Multimodal Camera-First Presentation Control System

Project Overview
- WAVE is a local-first desktop presentation control system that uses a standard laptop webcam and microphone to let presenters control slides hands-free. It combines real-time hand gesture recognition (MediaPipe + PyTorch MLP), conversational voice command parsing, click-through screen overlays (Air-Draw and Spotlight), and a traceable session log that exports notes, parked Q&A, and slide snapshots to Markdown, HTML, and PDF.

Requirements
- Operating System: Windows 10 or Windows 11 (required for click-through overlays).

- Hardware: Standard 720p (or higher) webcam and built-in or external microphone.

- Software (if running from source): Python 3.10+ (64-bit) with the required packages installed (opencv-python, mediapipe, torch, numpy, pillow, pynput, SpeechRecognition, faster-whisper).

Project Structure:
- main.py — Main desktop application and UI integration
- download_data.py — HaGRID dataset landmark extraction
- train_mlp.py — PyTorch MLP gesture classifier training
- evaluate_suite.py — Offline confusion matrix, robustness, and latency benchmarks
- calibration_panel.py / error_handler.py / personalization.py 
- build_exe.py — PyInstaller packaging script
- config.json — Saved user settings and hold durations

How to Run
Option 1: Run the Packaged build_exe.py
Open the folder containing the built executable (e.g., dist/).
Double-click WAVE.exe to launch the application (keep config.json in the same folder).
Allow Camera and Microphone permissions if prompted by Windows.

Option 2: Run from Python Source
Open a terminal inside the WAVE project folder:
cd path\to\WAVE
Install dependencies (if not already installed):
pip install opencv-python mediapipe torch numpy pillow pynput SpeechRecognition faster-whisper

Launch the application:
python main.py

How to Build the Executable
1. Ensure all dependencies are installed (see above).
2. Run the build script:
   python build_exe.py
3. The packaged application will appear in the `dist/WAVE/` folder.

Team & Credits
- Developed by Natalie Koa Hao Yee and Lester Liau Jiun Lang From Tunku Abdul Rahman University Management and Technology.
