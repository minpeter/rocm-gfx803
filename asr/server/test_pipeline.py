import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import asr_pipeline as ap  # noqa: E402

SR = ap.SAMPLE_RATE


def tone_with_gaps(sec, gaps):
    t = np.arange(int(sec * SR)) / SR
    w = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    for g in gaps:
        w[int((g - 0.1) * SR):int((g + 0.1) * SR)] = 0
    return w


def test_plan_cuts_at_quiet_points_and_bounds():
    w = tone_with_gaps(100, [18.5, 38.7, 60.2, 81.0])
    rms = ap.frame_rms(w)
    plan = ap.plan_chunks(rms, w.shape[0], 20, 3)
    assert plan[0][0] == 0 and plan[-1][1] == w.shape[0]
    for (s, e), (s2, _) in zip(plan, plan[1:]):
        assert e == s2
    assert all((e - s) / SR <= 23.01 for s, e in plan)
    for g, (_, e) in zip([18.5, 38.7, 60.2, 81.0], plan):
        assert abs(e / SR - g) < 0.2, (g, e / SR)


def test_short_and_empty():
    assert ap.plan_chunks(np.zeros(0, np.float32), 0) == []
    w = tone_with_gaps(5, [])
    assert ap.plan_chunks(ap.frame_rms(w), w.shape[0]) == [(0, w.shape[0])]


def test_bisect():
    w = tone_with_gaps(22, [10.5])
    cut = ap.bisect_point(w, 8.0)
    assert abs(cut / SR - 10.5) < 0.2
    assert ap.bisect_point(tone_with_gaps(12, []), 8.0) is None


def test_stitch():
    # Verify both ASCII and non-ASCII (Hangul via escapes) whitespace normalization.
    hello_a, hello_b, welcome = "\uc548\ub155", "\ud558\uc138\uc694", "\ubc18\uac11\uc2b5\ub2c8\ub2e4"
    assert (
        ap.stitch([f"{hello_a}  {hello_b}", "", " . ", f"  {welcome}\n", "..."])
        == f"{hello_a} {hello_b} {welcome}"
    )
    assert ap.stitch(["a  b", "", "  ", "c\nd"]) == "a b c d"
    assert ap.stitch([]) == ""


def test_clean_chunk_text_preserves_valid_speech():
    # Normal lecture sentences and short valid repetitions must NOT be touched.
    zeros_10 = " ".join(["0"] * 10)
    assert ap.clean_chunk_text(zeros_10) == zeros_10
    bits_16 = "0" * 16
    assert ap.clean_chunk_text(bits_16) == bits_16
    short_10 = " ".join(["ok"] * 10)
    assert ap.clean_chunk_text(short_10) == short_10
    normal = "look here 0 1 0 1 binary repeats like this yes yes understood"
    assert ap.clean_chunk_text(normal) == normal


def test_clean_chunk_text_collapses_hallucination_loops():
    # >= 15 consecutive repeats of a 2-25 char phrase -> capped at 3 repeats.
    spaced = "prefix " + " ".join(["thankyou."] * 18) + " suffix"
    assert ap.clean_chunk_text(spaced) == "prefix thankyou. thankyou. thankyou. suffix"

    contiguous = "right" * 20
    assert ap.clean_chunk_text(contiguous) == "rightrightright"

    # >= 8 consecutive repeats of a >= 4 non-space char phrase dominating > 60% of chunk (>= 60 chars).
    dominant = " ".join(["we will end today's lecture here."] * 9)
    expected = " ".join(["we will end today's lecture here."] * 3)
    assert ap.clean_chunk_text(dominant) == expected
    # Idempotence check.
    assert ap.clean_chunk_text(expected) == expected

    # Single-char degenerate loop (>= 20), including non-ASCII Unicode characters.
    assert ap.clean_chunk_text("a" * 35) == "aaa"
    assert ap.clean_chunk_text("\uc544" * 35) == "\uc544" * 3

    # stitch integrates clean_chunk_text.
    assert ap.stitch(["start", " ".join(["looped"] * 16), "end"]) == "start looped looped looped end"


def test_clean_chunk_text_no_catastrophic_backtracking():
    import time

    long_text = " ".join(f"word{i}" for i in range(400))
    t0 = time.perf_counter()
    assert ap.clean_chunk_text(long_text) == long_text
    assert time.perf_counter() - t0 < 0.2


def test_wav_roundtrip(tmp_path):
    import soundfile as sf
    w = tone_with_gaps(65, [20.0])
    p = str(tmp_path / "a.wav")
    sf.write(p, w, SR, subtype="PCM_16")
    rms, total = ap.wav_energy(p)
    assert total == w.shape[0]
    plan = ap.plan_chunks(rms, total, 20, 3)
    c = ap.read_chunk(p, *plan[1])
    assert c.shape[0] == plan[1][1] - plan[1][0]
