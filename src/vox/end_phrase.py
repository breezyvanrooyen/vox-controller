"""Say a phrase ("over and out") to end your turn and send it now.

Silence normally ends an utterance. In a noisy room the mic never goes quiet enough, so Vox keeps
listening until the 15 s cap. With this on, ``capture_utterance`` checks the last few seconds of your
speech every half second on a background thread. As soon as the phrase shows up, the turn ends. The
phrase is then removed from what you said, so it never reaches the brain, a message or a document.

Off by default. Settings → Listening → Knowing when you've finished.
"""

from __future__ import annotations

import re
import threading

import numpy as np

DEFAULT = "over and out"
CHECK_EVERY_S = 0.5     # how often the tail is checked while you talk
WINDOW_S = 3.0          # how much recent audio each check transcribes
MIN_AUDIO_S = 0.8       # don't check before there's enough audio to hold the phrase

_transcriber = None


def use_transcriber(t) -> None:
    """The loop hands over its Whisper model so the checks don't load a second copy."""
    global _transcriber
    _transcriber = t


def _setting(key: str, fallback):
    try:
        from vox.web import settings_store
        val = settings_store.get(key)
        return fallback if val is None else val
    except Exception:
        return fallback


def _words(text: str) -> list[str]:
    text = (text or "").lower().replace("&", " and ")
    return re.findall(r"[a-z0-9']+", text)


def phrase() -> str:
    """The active phrase, normalised ("over and out"), or "" when the feature is off."""
    if not _setting("end_phrase_enabled", False):
        return ""
    return " ".join(_words(str(_setting("end_phrase", DEFAULT) or DEFAULT)))


def _find(words: list[str], target: list[str]) -> int:
    """Index where the LAST occurrence of ``target`` starts in ``words``, or -1."""
    n = len(target)
    for i in range(len(words) - n, -1, -1):
        if words[i:i + n] == target:
            return i
    return -1


def heard(text: str, p: str | None = None) -> bool:
    p = phrase() if p is None else p
    return bool(p) and _find(_words(text), p.split()) >= 0


def strip(text: str, p: str | None = None) -> str:
    """Remove the phrase, and anything after it, from a transcript.

    "Tell Daniel I'm running late, over and out." → "Tell Daniel I'm running late"
    Works on the original text so its casing and punctuation are kept.
    """
    p = phrase() if p is None else p
    if not p or not text:
        return text
    target = p.split()
    # Match word by word in the original string, allowing any punctuation/space between words.
    parts = [r"(?:and|&)" if w == "and" else re.escape(w) for w in target]
    pattern = r"(?<![\w])" + r"[\W_]*".join(parts) + r"(?![\w])"
    matches = list(re.finditer(pattern, text, flags=re.IGNORECASE))
    if not matches:
        return text
    return text[:matches[-1].start()].rstrip(" \t\n,;:-—–.")


class Watcher:
    """Lives for one capture. ``poll(collected)`` is called after every frame and returns True once
    the phrase has been heard. Never blocks the caller: transcription runs on a daemon thread, one at
    a time, and any error just means no early end (silence still ends the turn as before)."""

    def __init__(self, sample_rate: int, frame_samples: int, p: str):
        self._p = p
        self._sr = sample_rate
        self._every = max(1, int(CHECK_EVERY_S * sample_rate / frame_samples))
        self._min = max(1, int(MIN_AUDIO_S * sample_rate / frame_samples))
        self._window = max(1, int(WINDOW_S * sample_rate / frame_samples))
        self._next = self._min
        self._busy = False
        self.found = False

    @classmethod
    def start(cls, cfg) -> "Watcher | None":
        p = phrase()
        if not p or _transcriber is None:
            return None
        return cls(cfg.sample_rate, cfg.frame_samples, p)

    def poll(self, collected: list) -> bool:
        if self.found:
            return True
        if len(collected) >= self._next and not self._busy:
            self._next = len(collected) + self._every
            self._busy = True
            tail = np.concatenate(collected[-self._window:])
            threading.Thread(target=self._check, args=(tail,), daemon=True).start()
        return self.found

    def _check(self, audio) -> None:
        try:
            text = _transcriber.transcribe(audio)
            if heard(text, self._p):
                self.found = True
        except Exception:
            pass
        finally:
            self._busy = False
