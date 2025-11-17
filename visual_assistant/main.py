"""Entry point for the Groq-powered visual assistant."""

from __future__ import annotations

import signal
import sys
import threading
import time
from collections import defaultdict
from typing import Iterable, List

import cv2
import numpy as np

from .camera.sources import CameraStream
from .config import AppConfig, parse_args
from .detection.depth import DepthEstimator, DepthResult
from .detection.detector import Detection, DetectionEngine
from .groq_client import GroqClient
from .speech.stt import SpeechRecognizer
from .speech.tts import TTSManager
from .targets import TargetRegistry
from .triggers.hotkeys import HotkeyManager
from .utils import configure_logging, logger

try:
    from .vision.person_id import PersonIdentifier
except Exception as exc:  # pragma: no cover - optional dependency
    PersonIdentifier = None  # type: ignore
    logger.warning("Person identification module unavailable: %s", exc)


COOLDOWN_SECONDS = 6.0
PERSON_MODE_WINDOW_SECONDS = 5.0
SCENE_COOLDOWN_SECONDS = 8.0


def graceful_shutdown(signum, frame) -> None:  # pragma: no cover - signal handler
    raise KeyboardInterrupt


def depth_descriptor(depth_value: float | None) -> str:
    if depth_value is None:
        return ""
    if depth_value < 0.25:
        return "very close"
    if depth_value < 0.5:
        return "nearby"
    if depth_value < 0.75:
        return "mid-range"
    return "far"


def format_distance(depth_value: float | None) -> str:
    if depth_value is None:
        return ""
    # Depth is normalised in [0, 1]; map to a rough metric distance band.
    clamped = max(0.0, min(1.0, depth_value))
    meters = 0.4 + (clamped * 4.0)
    return f"~{meters:.1f}m away"


def annotate_frame(frame: np.ndarray, detections: Iterable[Detection]) -> np.ndarray:
    for det in detections:
        x1, y1, x2, y2 = det.bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{det.label} {det.confidence:.2f}"
        distance_text = format_distance(det.depth)
        if distance_text:
            label += f" {distance_text}"
        cv2.putText(frame, label, (x1, max(20, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    return frame


def extract_targets(text: str, groq: GroqClient | None, model: str) -> List[str]:
    text = text.strip()
    if not text:
        return []
    if not groq:
        tokens = [token for token in text.replace(",", " ").split() if len(token) > 2]
        return list(dict.fromkeys(tokens))
    prompt = (
        "Instruction: '" + text + "'.\n"
        "List the distinct real-world object categories the user wants located."
        " Respond with a comma-separated list in lowercase."
    )
    response = groq.chat(prompt=prompt, model=model, system_prompt="You extract object classes for computer vision filtering.")
    cleaned = [item.strip().lower() for item in response.split(",") if item.strip()]
    return list(dict.fromkeys(cleaned))


def build_detection_summary(det: Detection, targets: Iterable[str]) -> str:
    depth_label = depth_descriptor(det.depth)
    distance_text = format_distance(det.depth)
    base = f"{det.label} detected at confidence {det.confidence:.2f}"
    if distance_text:
        base += f", {distance_text}"
    elif depth_label:
        base += f" and appears {depth_label}"
    if det.label.lower() in targets:
        base += " (target)"
    return base


def run_app(config: AppConfig) -> None:
    configure_logging()
    logger.info("Starting assistant with camera source %s", config.camera_source)

    groq_client = GroqClient(api_key=config.groq_api_key) if config.use_groq else None
    recognizer = SpeechRecognizer()
    tts = TTSManager(enabled=config.enable_tts)
    target_registry = TargetRegistry(config.target_seed)
    detection_engine = DetectionEngine(
        conf_threshold=config.object_confidence_threshold,
        device=config.device,
    )
    depth_estimator: DepthEstimator | None = None
    if config.use_depth:
        try:
            depth_estimator = DepthEstimator(device=config.device)
            logger.info("Depth estimator initialised on %s", config.device or "auto")
        except Exception as exc:
            logger.warning("Depth estimation disabled: %s", exc)
            depth_estimator = None

    person_identifier = None
    if config.should_use_face_id and PersonIdentifier is not None:
        try:
            assert config.people_gallery is not None
            person_identifier = PersonIdentifier(config.people_gallery, tolerance=config.face_match_threshold)
            logger.info("Loaded people gallery from %s", config.people_gallery)
        except Exception as exc:  # pragma: no cover - optional path
            logger.warning("People identification disabled: %s", exc)

    listen_lock = threading.Lock()
    people_event = threading.Event()
    notification_cache: dict[str, float] = defaultdict(float)
    scene_last_summary = 0.0

    def handle_listen() -> None:
        if not groq_client:
            logger.warning("Groq disabled; cannot transcribe voice commands.")
            tts.speak("Voice commands need Groq enabled.")
            return
        if not listen_lock.acquire(blocking=False):
            logger.debug("Listen request ignored; another capture in progress")
            return

        def worker() -> None:
            tts.speak("Listening.")
            try:
                transcript = recognizer.record_and_transcribe(
                    seconds=config.transcription_seconds,
                    groq=groq_client,
                    model=config.groq_whisper_model,
                )
            except Exception as exc:  # pragma: no cover - runtime capture errors
                logger.error("Transcription failed: %s", exc)
                tts.speak("I didn't catch that.")
                listen_lock.release()
                return
            listen_lock.release()
            if not transcript:
                tts.speak("No speech detected.")
                return
            logger.info("Transcript: %s", transcript)
            new_targets = extract_targets(transcript, groq_client, config.groq_model)
            if not new_targets:
                tts.speak("I could not extract any objects.")
                return
            target_registry.clear()
            for target in new_targets:
                target_registry.add(target)
            tts.speak("Looking for " + ", ".join(new_targets))

        threading.Thread(target=worker, daemon=True).start()

    def handle_people() -> None:
        if person_identifier is None:
            logger.warning("People identification unavailable.")
            tts.speak("People identification is disabled.")
            return
        logger.info("Scheduling people identification scan.")
        people_event.set()
        tts.speak("Checking identities.")

    signal.signal(signal.SIGINT, graceful_shutdown)

    with CameraStream(config.camera_source) as camera, HotkeyManager() as hotkeys:
        hotkeys.register(config.hotkey_volume_up, handle_people)
        hotkeys.register(config.hotkey_volume_down, handle_listen)

        last_people_scan = 0.0
        frame_index = 0

        try:
            while True:
                frame = camera.read()
                if frame is None or frame.data is None:
                    time.sleep(0.01)
                    continue
                frame_index += 1
                image = frame.data.copy()

                detections: List[Detection] = []
                if frame_index % config.detection_stride_frames == 0:
                    detections = detection_engine.detect(image)

                depth_result: DepthResult | None = None
                if depth_estimator and detections and frame_index % config.depth_stride_frames == 0:
                    depth_result = depth_estimator.predict(image)
                    for det in detections:
                        det.depth = DepthEstimator.depth_for_bbox(depth_result, det.bbox)

                active_targets = target_registry.snapshot()
                detection_summaries: list[str] = []
                target_announced = False

                for det in detections:
                    if person_identifier is not None and det.label.lower() == "person":
                        continue
                    summary = build_detection_summary(det, active_targets)
                    detection_summaries.append(summary)
                    label_key = det.label.lower()
                    if label_key in active_targets:
                        target_registry.mark_seen(label_key)
                        now = time.time()
                        if now - notification_cache[label_key] > COOLDOWN_SECONDS:
                            if groq_client:
                                prompt = (
                                    "We are guiding a visually impaired user."
                                    f" Target list: {', '.join(active_targets)}."
                                    f" Current sighting: {summary}."
                                    " Respond in <=18 words, actionable and warm. Include distance."
                                )
                                try:
                                    message = groq_client.chat(
                                        prompt=prompt,
                                        model=config.groq_model,
                                        system_prompt="You are a concise assistive vision narrator.",
                                    )
                                except Exception as exc:  # pragma: no cover
                                    logger.error("Groq narration failed: %s", exc)
                                    prefix = depth_descriptor(det.depth)
                                    distance_text = format_distance(det.depth)
                                    message = f"{det.label} spotted {distance_text or prefix}."
                            else:
                                prefix = depth_descriptor(det.depth)
                                distance_text = format_distance(det.depth)
                                details = distance_text or prefix or "in frame"
                                message = f"{det.label} spotted {details}."
                            tts.speak(message)
                            notification_cache[label_key] = now
                            target_announced = True

                if (
                    len(detection_summaries) > 1
                    and not target_announced
                    and time.time() - scene_last_summary > SCENE_COOLDOWN_SECONDS
                ):
                    try:
                        if groq_client:
                            narration = groq_client.summarize_detections(detection_summaries, model=config.groq_model)
                        else:
                            narration = "; ".join(detection_summaries[:3])
                    except Exception as exc:  # pragma: no cover
                        logger.error("Groq scene summary failed: %s", exc)
                        narration = "; ".join(detection_summaries[:3])
                    tts.speak(narration)
                    scene_last_summary = time.time()

                if people_event.is_set() and person_identifier is not None:
                    now = time.time()
                    if now - last_people_scan > PERSON_MODE_WINDOW_SECONDS:
                        hits = person_identifier.identify(image)
                        if hits:
                            names = ", ".join(hit.name for hit in hits)
                            tts.speak(f"I can see {names}.")
                        else:
                            tts.speak("No enrolled faces in view.")
                        last_people_scan = now
                    people_event.clear()

                if config.show_window:
                    annotated = annotate_frame(image.copy(), detections)
                    cv2.imshow("Visual Assistant", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        except KeyboardInterrupt:
            logger.info("Assistant stopped by user.")
        finally:
            if config.show_window:
                cv2.destroyAllWindows()
            tts.stop()


def main(argv: Iterable[str] | None = None) -> None:
    config = parse_args(argv)
    run_app(config)


if __name__ == "__main__":
    main(sys.argv[1:])
