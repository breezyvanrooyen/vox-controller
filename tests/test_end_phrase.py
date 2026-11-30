"""Ending a turn by saying "over and out" (vox/end_phrase.py + capture_utterance)."""

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from vox import audio, end_phrase


@pytest.fixture
def phrase_on(monkeypatch):
    vals = {"end_phrase_enabled": True, "end_phrase": "over and out"}
    monkeypatch.setattr(end_phrase, "_setting", lambda k, f: vals.get(k, f))
    return vals


@pytest.mark.parametrize("text,want", [
    ("Tell Daniel I'm running late, over and out.", "Tell Daniel I'm running late"),
    ("tell daniel I'm running late. Over and out", "tell daniel I'm running late"),
    ("Send it. Over & out!", "Send it"),
    ("Over-and-out", ""),
    ("over and out, actually wait", ""),            # anything after the phrase goes too
    ("we're all over and outside now", "we're all over and outside now"),  # not the phrase
    ("hand it over", "hand it over"),
])
def test_strip(phrase_on, text, want):
    assert end_phrase.strip(text) == want


def test_strip_is_noop_when_off(monkeypatch):
    monkeypatch.setattr(end_phrase, "_setting", lambda k, f: False if k == "end_phrase_enabled" else f)
    assert end_phrase.phrase() == ""
    assert end_phrase.strip("ok over and out") == "ok over and out"


def test_custom_phrase(phrase_on):
    phrase_on["end_phrase"] = "Send It Now"
    assert end_phrase.phrase() == "send it now"
    assert end_phrase.strip("hello there, send it now.") == "hello there"
    assert end_phrase.heard("Hello. Send it now!")


class _FakeTranscriber:
    """Says "over and out" once the capture holds a loud marker frame."""
    def __init__(self):
        self.calls = 0
    def transcribe(self, audio, hotwords=""):
        self.calls += 1
        return "blah blah over and out" if (audio == 7777).any() else "blah blah"


def _cfg():
    return SimpleNamespace(sample_rate=16000, frame_samples=512, silence_seconds=0.5,
                           listen_timeout_seconds=5, max_utterance_seconds=15.0, speech_rms=150.0,
                           end_rms_ratio=0.5, turn_detection="vad", min_endpointing_delay=0.6,
                           max_endpointing_delay=3.0, preroll_frames=5,
                           voice_endpointing=False)  # these tests model loud SPEECH-like noise


def test_noisy_room_ends_on_phrase(phrase_on, monkeypatch):
    """Constant loud noise never ends the turn by silence; saying the phrase does, long before the cap."""
    fake = _FakeTranscriber()
    monkeypatch.setattr(end_phrase, "_transcriber", fake)
    monkeypatch.setattr(audio, "_setting", lambda k, f: f)
    sent = {"n": 0}

    def frames():
        while True:
            sent["n"] += 1
            v = 7777 if sent["n"] == 60 else 3000      # ~2 s in, the user says the phrase
            time.sleep(0.001)
            yield np.full(512, v, dtype=np.int16)

    out = audio.capture_utterance(frames(), _cfg(), end_phrase=True)
    assert out is not None
    secs = len(out) / 16000
    assert secs < 5, f"kept listening for {secs:.1f}s"
    assert fake.calls >= 1


def test_without_flag_noise_runs_to_cap(phrase_on, monkeypatch):
    fake = _FakeTranscriber()
    monkeypatch.setattr(end_phrase, "_transcriber", fake)
    monkeypatch.setattr(audio, "_setting", lambda k, f: f)
    cfg = _cfg()
    cfg.max_utterance_seconds = 3.0

    def frames():
        while True:
            yield np.full(512, 3000, dtype=np.int16)

    out = audio.capture_utterance(frames(), cfg)            # idle / barge-in captures: no checks
    assert len(out) / 16000 >= 2.9
    assert fake.calls == 0


def test_watcher_survives_transcriber_error(phrase_on, monkeypatch):
    class Boom:
        def transcribe(self, *a, **k):
            raise RuntimeError("nope")
    monkeypatch.setattr(end_phrase, "_transcriber", Boom())
    w = end_phrase.Watcher.start(_cfg())
    frames = [np.zeros(512, dtype=np.int16)] * 40
    assert w.poll(frames) is False
    deadline = time.time() + 2
    while w._busy and time.time() < deadline:
        time.sleep(0.01)
    assert w.poll(frames) is False


def test_steady_noise_is_not_a_turn(monkeypatch):
    """A fan above the volume threshold, with nobody talking, no longer starts a turn or holds one
    open to the cap: the real Silero detector hears no voice, so it counts as silence and the wait
    times out (back to idle) as it would in a quiet room."""
    monkeypatch.setattr(audio, "_setting", lambda k, f: f)
    cfg = _cfg()
    cfg.voice_endpointing = True
    cfg.frame_samples = 1280
    rng = np.random.default_rng(0)

    def frames():
        while True:
            yield rng.normal(0, 400, 1280).astype(np.int16)    # rms ~400, above speech_rms=150

    assert audio.capture_utterance(frames(), cfg, silence_seconds=1.8, listen_timeout=2) is None


def test_voice_keeps_turn_open(monkeypatch):
    """While the detector hears voice, loud audio still holds the turn (up to the cap)."""
    monkeypatch.setattr(audio, "_setting", lambda k, f: f)
    monkeypatch.setattr(audio._VoiceTracker, "start",
                        classmethod(lambda cls, cfg: cls(lambda a: np.ones(len(a) // 512), cfg.frame_samples)))
    cfg = _cfg()
    cfg.max_utterance_seconds = 3.0
    cfg.frame_samples = 1280

    def frames():
        while True:
            yield np.full(1280, 3000, dtype=np.int16)

    out = audio.capture_utterance(frames(), cfg, silence_seconds=0.5)
    assert len(out) / 16000 >= 2.9
