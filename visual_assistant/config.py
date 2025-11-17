"""Runtime configuration objects for the visual assistant."""

from __future__ import annotations

import argparse
import os
import pathlib
from dataclasses import dataclass, field
from typing import Iterable, List, Sequence

from .groq_settings import get_setting, save_settings

DEFAULT_VOLUME_UP = "volume up"
DEFAULT_VOLUME_DOWN = "volume down"


@dataclass(slots=True)
class AppConfig:
    """Container for runtime configuration."""

    camera_source: str
    use_depth: bool = True
    use_groq: bool = True
    transcription_seconds: float = 5.0
    hotkey_volume_up: str = DEFAULT_VOLUME_UP
    hotkey_volume_down: str = DEFAULT_VOLUME_DOWN
    object_confidence_threshold: float = 0.35
    target_persistence_frames: int = 15
    groq_model: str = get_setting("model", "llama-3.1-8b-instant")
    groq_whisper_model: str = "whisper-large-v3"
    groq_api_key: str | None = None
    people_gallery: pathlib.Path | None = None
    face_match_threshold: float = 0.5
    enable_face_id: bool = True
    enable_tts: bool = True
    detection_stride_frames: int = 1
    depth_stride_frames: int = 2
    device: str | None = None
    show_window: bool = True

    target_seed: Sequence[str] = field(default_factory=tuple)

    @property
    def should_use_face_id(self) -> bool:
        return self.enable_face_id and self.people_gallery is not None


def parse_args(argv: Iterable[str] | None = None) -> AppConfig:
    parser = argparse.ArgumentParser(description="Groq-powered visual assistant")
    parser.add_argument(
        "--camera",
        dest="camera_source",
        default="0",
        help="Camera index (e.g. 0) or stream URL (rtsp/http).",
    )
    parser.add_argument(
        "--no-depth",
        action="store_false",
        dest="use_depth",
        help="Disable depth estimation (saves resources).",
    )
    parser.add_argument(
        "--no-groq",
        action="store_false",
        dest="use_groq",
        help="Skip Groq LLM/Whisper calls; runs locally only.",
    )
    parser.add_argument(
        "--groq-model",
        dest="groq_model",
        default=get_setting("model", "llama-3.1-8b-instant"),
        help="Groq chat completion model to narrate detections.",
    )
    parser.add_argument(
        "--groq-whisper",
        dest="groq_whisper_model",
        default="whisper-large-v3",
        help="Groq speech-to-text model name.",
    )
    parser.add_argument(
        "--groq-api-key",
        dest="groq_api_key",
        default=get_setting("api_key"),
        help="Override the Groq API key instead of relying on the environment variable.",
    )
    parser.add_argument(
        "--volume-up",
        dest="hotkey_volume_up",
        default=DEFAULT_VOLUME_UP,
        help="Hotkey label for the people-identification trigger.",
    )
    parser.add_argument(
        "--volume-down",
        dest="hotkey_volume_down",
        default=DEFAULT_VOLUME_DOWN,
        help="Hotkey label for the listen trigger.",
    )
    parser.add_argument(
        "--people",
        dest="people_gallery",
        default="people_gallery",
        help="Directory holding enrolled identities (sub-directories per person).",
    )
    parser.add_argument(
        "--no-face-id",
        action="store_false",
        dest="enable_face_id",
        help="Disable the face identification module entirely.",
    )
    parser.add_argument(
        "--device",
        dest="device",
        default=None,
        help="Torch device override (cpu, cuda, mps).",
    )
    parser.add_argument(
        "--no-display",
        action="store_false",
        dest="show_window",
        help="Disable the OpenCV preview window (headless mode).",
    )
    parser.add_argument(
        "--targets",
        dest="target_seed",
        nargs="*",
        default=(),
        help="Seed the watch list of objects to track (space separated).",
    )

    args = parser.parse_args(argv)
    gallery = pathlib.Path(args.people_gallery).expanduser()
    if not gallery.exists():
        gallery = None

    resolved_api_key = args.groq_api_key or os.getenv("GROQ_API_KEY") or get_setting("api_key")
    save_settings(model=args.groq_model, api_key=resolved_api_key)

    return AppConfig(
        camera_source=args.camera_source,
        use_depth=args.use_depth,
        use_groq=args.use_groq,
        hotkey_volume_up=args.hotkey_volume_up,
        hotkey_volume_down=args.hotkey_volume_down,
        people_gallery=gallery,
        enable_face_id=args.enable_face_id,
        device=args.device,
        target_seed=args.target_seed,
        show_window=args.show_window,
        groq_model=args.groq_model,
        groq_whisper_model=args.groq_whisper_model,
        groq_api_key=resolved_api_key,
    )
