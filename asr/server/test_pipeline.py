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
    assert ap.stitch(["안녕  하세요", "", " . ", "  반갑습니다\n", "..."]) == "안녕 하세요 반갑습니다"
    assert ap.stitch(["a  b", "", "  ", "c\nd"]) == "a b c d"
    assert ap.stitch([]) == ""


def test_clean_chunk_text_preserves_valid_speech():
    # Normal lecture sentences and short valid repetitions must NOT be touched.
    zeros_10 = " ".join(["0"] * 10)
    assert ap.clean_chunk_text(zeros_10) == zeros_10
    bits_16 = "0" * 16
    assert ap.clean_chunk_text(bits_16) == bits_16
    yogo_10 = " ".join(["요거"] * 10)
    assert ap.clean_chunk_text(yogo_10) == yogo_10
    normal = "자 여기 보시면 0 1 0 1 이렇게 이진수가 반복되고요 네 네 알겠습니다"
    assert ap.clean_chunk_text(normal) == normal


def test_clean_chunk_text_collapses_hallucination_loops():
    # >= 15 consecutive repeats of a 2-25 char phrase -> capped at 3 repeats.
    spaced = "앞문장 " + " ".join(["감사합니다."] * 18) + " 뒷문장"
    assert ap.clean_chunk_text(spaced) == "앞문장 감사합니다. 감사합니다. 감사합니다. 뒷문장"

    contiguous = "그렇죠" * 20
    assert ap.clean_chunk_text(contiguous) == "그렇죠그렇죠그렇죠"

    # >= 8 consecutive repeats of a >= 4 non-space char phrase dominating > 60% of chunk (>= 60 chars).
    dominant = " ".join(["오늘 수업은 여기서 마치겠습니다."] * 9)
    expected = " ".join(["오늘 수업은 여기서 마치겠습니다."] * 3)
    assert ap.clean_chunk_text(dominant) == expected
    # Idempotence check.
    assert ap.clean_chunk_text(expected) == expected

    # Single-char degenerate loop (>= 20).
    assert ap.clean_chunk_text("아" * 35) == "아아아"

    # stitch integrates clean_chunk_text.
    assert ap.stitch(["시작", " ".join(["반복구간"] * 16), "끝"]) == "시작 반복구간 반복구간 반복구간 끝"


def test_clean_chunk_text_no_catastrophic_backtracking():
    import time

    long_text = " ".join(f"단어{i}" for i in range(400))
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
