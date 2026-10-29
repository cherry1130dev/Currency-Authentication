"""
Voice output engine for visually impaired users.
Provides non-blocking, asynchronous speech announcements using pyttsx3.
Includes intelligent debouncing and cooldown to prevent repetitive audio stutter.
"""

import time
import queue
import logging
import threading
from typing import Optional

from config import AppConfig, DEFAULT_CONFIG

logger = logging.getLogger("Voice")


class VoiceAssistant:
    """
    Asynchronous voice feedback manager.
    Runs speech synthesis in an isolated daemon thread to guarantee
    that computer vision and video display remain at a silky-smooth 30+ FPS.
    """

    def __init__(self, config: Optional[AppConfig] = None):
        self.config = config or DEFAULT_CONFIG
        self.enabled = self.config.enable_voice
        self.cooldown = self.config.voice_cooldown_sec

        self._queue: queue.Queue[str] = queue.Queue(maxsize=10)
        self._last_speech_time = 0.0
        self._last_phrase = ""
        self._running = False
        self._worker_thread: Optional[threading.Thread] = None

        if self.enabled:
            self._start_worker()

    def _start_worker(self):
        """Launches the dedicated TTS background thread."""
        self._running = True
        self._worker_thread = threading.Thread(target=self._speech_loop, daemon=True)
        self._worker_thread.start()

    def _speech_loop(self):
        """Worker loop that initializes pyttsx3 engine and processes queued utterances."""
        engine = None
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.setProperty('rate', self.config.voice_rate)
            engine.setProperty('volume', self.config.voice_volume)
        except Exception as e:
            logger.warning("pyttsx3 engine initialization warning: %s. Audio output will be logged to console.", e)
            engine = None

        while self._running:
            try:
                phrase = self._queue.get(timeout=0.3)
                if not phrase:
                    continue

                logger.info("[VOICE ANNOUNCEMENT]: \"%s\"", phrase)
                if engine is not None:
                    try:
                        engine.say(phrase)
                        engine.runAndWait()
                    except Exception as e:
                        logger.error("TTS speech error: %s", e)
                        # Re-init engine if it crashes
                        try:
                            import pyttsx3
                            engine = pyttsx3.init()
                        except Exception:
                            engine = None

                self._queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                logger.error("Unexpected error in voice worker: %s", e)

    def speak(self, text: str, force: bool = False):
        """
        Enqueues text for speech with debouncing.
        If force=True, bypasses the time cooldown.
        """
        if not self.enabled:
            return

        now = time.time()
        # Debounce duplicate phrase within cooldown window
        if not force and text == self._last_phrase and (now - self._last_speech_time) < self.cooldown:
            return

        # Debounce any phrase if last speech was too recent
        if not force and (now - self._last_speech_time) < (self.cooldown * 0.75):
            return

        self._last_phrase = text
        self._last_speech_time = now

        # Drop old pending items to keep speech immediate and relevant
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

        try:
            self._queue.put_nowait(text)
        except queue.Full:
            pass

    def announce_authentication(self, verdict: str, denomination: str, metal_detected: bool = False):
        """Formats and triggers domain-specific announcements for currency authentication."""
        if metal_detected:
            self.speak("Alert. Metal detected near currency note.", force=True)
            return

        if verdict == "GENUINE":
            self.speak(f"Genuine {denomination} rupee note.")
        elif verdict == "FAKE":
            self.speak("Warning. Fake note detected.")
        elif verdict == "UNCERTAIN":
            self.speak("Note unclear. Please adjust position.")

    def set_enabled(self, enabled: bool):
        """Toggles voice synthesis on or off."""
        self.enabled = enabled
        if enabled and not self._running:
            self._start_worker()

    def stop(self):
        """Stops background speech loop."""
        self._running = False
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.0)
