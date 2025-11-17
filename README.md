# Visual Assistant Prototype

This repository hosts a Python prototype of a wearable-aware visual assistant driven by Groq LLM inference. It combines real-time object detection, depth perception, voice interaction, and people identification that is gated behind hardware trigger events (mapped to the host machine's volume keys).

## Feature Overview

- **Volume-Button Workflow**: Map `Volume Up` / `Volume Down` key events from a paired Android device (via Bluetooth keyboard modes or key remapping tools) to control the assistant without touching the laptop.
- **Voice Command Loop**: Press `Volume Up` to capture a short 5-second voice instruction (microphone) and transcribe it through Groq Whisper acceleration. The detected object classes become the assistant's focus until cleared.
- **Real-Time Vision Stack**:
  - Object detection powered by Ultralytics YOLOv8 (`yolov8n.pt` by default).
  - Depth estimation using Intel ISL MiDaS (DPT-Hybrid) for relative distance probes.
  - Optional face identification (requires enrolment images) activated only when the `Volume Down` trigger is held.
- **Narration via Text-to-Speech**: `pyttsx3` provides offline speech to relay findings. Groq LLMs add natural language enrichment when describing scenes.
- **Android Camera Support**: Consume either a directly attached webcam (`cv2.VideoCapture(0)`) or an IP camera stream exposed from a wearable/phone (for example the "IP Webcam" Android app over RTSP/HTTP).

## Quick Start

1. **Environment**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip wheel
   pip install -r requirements.txt
   ```

2. **Groq Credentials**
   ```powershell
   setx GROQ_API_KEY "<your_api_key>"
   ```
   Restart the shell (or export in-session with `$Env:GROQ_API_KEY = '...';`).

3. **Optional: Face Enrolment**
   Populate `people_gallery/` with sub-folders per person. Example:
   ```text
   people_gallery/
     alex/
       alex_1.jpg
       alex_2.jpg
     priya/
       priya_a.png
   ```
   The assistant labels faces only while the `Volume Down` trigger is active.

4. **Run the Assistant**
   ```powershell
   python -m visual_assistant.main --camera 0 --use-groq
   ```
   - `--camera` accepts either an integer index (webcam) or a network stream URL.
   - Use `--no-depth` to disable depth inference on low-end hardware.

5. **Using Android Volume Keys**
   - Pair the wearable/phone with the laptop as a Bluetooth keyboard, or use `scrcpy`/`ADB` key injection to forward volume presses.
   - `Volume Up`: records the instruction ("find red mug").
   - `Volume Down`: toggles the people-identification window for the next few frames.

## Repository Layout

```
visual_assistant/
  __init__.py
  config.py
  groq_client.py
  main.py
  targets.py
  utils.py
  camera/
    __init__.py
    sources.py
  detection/
    __init__.py
    detector.py
    depth.py
  speech/
    __init__.py
    stt.py
    tts.py
  triggers/
    __init__.py
    hotkeys.py
  vision/
    __init__.py
    person_id.py
people_gallery/ (user-supplied)
requirements.txt
README.md
``` 

## Next Steps

- Add custom trigger integrations (BLE buttons, foot pedals, etc.).
- Extend Groq-driven conversational capabilities (summaries, contextual Q&A).
- Port the camera capture loop to interact directly with an on-device Android service when moving beyond prototype stage.
