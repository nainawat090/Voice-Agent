"""
Voice Activity Detection (VAD) using Silero VAD.
Detects speech vs silence in audio streams to avoid unnecessary STT calls.
"""
import io
import time
import numpy as np
from utils.logger import get_logger

logger = get_logger(__name__)

# VAD config
SAMPLE_RATE = 16000
CHUNK_SIZE = 512          # samples per chunk (32ms at 16kHz)
SPEECH_THRESHOLD = 0.5    # confidence threshold to classify as speech
SILENCE_THRESHOLD = 0.3   # below this = silence
MIN_SPEECH_DURATION = 0.3 # seconds of speech before triggering
MIN_SILENCE_DURATION = 0.8 # seconds of silence before ending

_vad_model = None
_vad_utils = None


def _load_vad():
    """Lazy load Silero VAD model."""
    global _vad_model, _vad_utils
    if _vad_model is None:
        try:
            import torch
            model, utils = torch.hub.load(
                repo_or_dir="snakers4/silero-vad",
                model="silero_vad",
                force_reload=False,
                onnx=False,
            )
            _vad_model = model
            _vad_utils = utils
            logger.info("Silero VAD model loaded.")
        except Exception as exc:
            logger.warning("Silero VAD load failed: %s — using energy-based fallback", exc)
            _vad_model = "fallback"
    return _vad_model, _vad_utils


def _energy_based_vad(audio_chunk: bytes) -> float:
    """
    Fallback VAD using RMS energy when Silero is unavailable.
    Returns a pseudo-confidence score between 0 and 1.
    """
    try:
        samples = np.frombuffer(audio_chunk, dtype=np.int16).astype(np.float32)
        if len(samples) == 0:
            return 0.0
        rms = np.sqrt(np.mean(samples ** 2))
        # Normalize: typical speech RMS ~1000-5000, silence ~0-200
        score = min(rms / 3000.0, 1.0)
        return float(score)
    except Exception:
        return 0.0


def detect_speech(audio_chunk: bytes, sample_rate: int = SAMPLE_RATE) -> dict:
    """
    Detect whether an audio chunk contains speech.

    Args:
        audio_chunk: Raw PCM audio bytes
        sample_rate: Audio sample rate (default 16000)

    Returns:
        {
            "is_speech": bool,
            "confidence": float,
            "method": "silero" | "energy"
        }
    """
    model, utils = _load_vad()

    if model == "fallback":
        confidence = _energy_based_vad(audio_chunk)
        is_speech = confidence >= SPEECH_THRESHOLD
        return {"is_speech": is_speech, "confidence": confidence, "method": "energy"}

    try:
        import torch
        samples = np.frombuffer(audio_chunk, dtype=np.int16).astype(np.float32) / 32768.0
        tensor = torch.from_numpy(samples)
        confidence = float(model(tensor, sample_rate).item())
        is_speech = confidence >= SPEECH_THRESHOLD
        logger.debug("VAD: confidence=%.3f | speech=%s", confidence, is_speech)
        return {"is_speech": is_speech, "confidence": confidence, "method": "silero"}
    except Exception as exc:
        logger.warning("Silero VAD inference failed: %s — using energy fallback", exc)
        confidence = _energy_based_vad(audio_chunk)
        return {"is_speech": confidence >= SPEECH_THRESHOLD, "confidence": confidence, "method": "energy"}


def detect_silence(audio_chunk: bytes, sample_rate: int = SAMPLE_RATE) -> dict:
    """
    Detect whether an audio chunk is silence (inverse of speech detection).

    Returns:
        {
            "is_silence": bool,
            "confidence": float
        }
    """
    result = detect_speech(audio_chunk, sample_rate)
    return {
        "is_silence": not result["is_speech"],
        "confidence": 1.0 - result["confidence"],
    }


class StreamingVAD:
    """
    Stateful VAD for streaming audio.
    Buffers chunks and emits events: speech_start, speech_end, silence.
    """

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        speech_threshold: float = SPEECH_THRESHOLD,
        silence_duration: float = MIN_SILENCE_DURATION,
        speech_duration: float = MIN_SPEECH_DURATION,
    ):
        self.sample_rate = sample_rate
        self.speech_threshold = speech_threshold
        self.silence_duration = silence_duration
        self.speech_duration = speech_duration

        self._speech_buffer: list[bytes] = []
        self._in_speech = False
        self._speech_start_time = None
        self._last_speech_time = None

    def process_chunk(self, chunk: bytes) -> dict:
        """
        Process one audio chunk.

        Returns event dict:
            {
                "event": "speech_start" | "speech_end" | "silence" | "speech",
                "audio": bytes | None,   # full speech segment on speech_end
                "is_speech": bool,
                "confidence": float,
            }
        """
        now = time.time()
        result = detect_speech(chunk, self.sample_rate)
        is_speech = result["is_speech"]
        confidence = result["confidence"]

        if is_speech:
            self._last_speech_time = now
            self._speech_buffer.append(chunk)

            if not self._in_speech:
                # Check if we've had enough speech to trigger start
                speech_so_far = len(self._speech_buffer) * CHUNK_SIZE / self.sample_rate
                if speech_so_far >= self.speech_duration:
                    self._in_speech = True
                    self._speech_start_time = now
                    logger.debug("VAD: speech_start")
                    return {"event": "speech_start", "audio": None, "is_speech": True, "confidence": confidence}

            return {"event": "speech", "audio": None, "is_speech": True, "confidence": confidence}

        else:
            # Silence chunk
            if self._in_speech:
                silence_elapsed = now - (self._last_speech_time or now)
                if silence_elapsed >= self.silence_duration:
                    # End of speech detected
                    self._in_speech = False
                    full_audio = b"".join(self._speech_buffer)
                    self._speech_buffer = []
                    logger.debug(
                        "VAD: speech_end | duration=%.2fs | bytes=%d",
                        silence_elapsed, len(full_audio),
                    )
                    return {"event": "speech_end", "audio": full_audio, "is_speech": False, "confidence": confidence}

            return {"event": "silence", "audio": None, "is_speech": False, "confidence": confidence}

    def reset(self):
        """Reset VAD state for a new session."""
        self._speech_buffer = []
        self._in_speech = False
        self._speech_start_time = None
        self._last_speech_time = None