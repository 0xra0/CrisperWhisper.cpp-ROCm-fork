#!/usr/bin/env python3
"""
crisper_to_srt.py

Subtitle-oriented SRT builder for CrisperWhisper.cpp v0.2+ JSON.

Design:
- consumes the corrected top-level data["words"] directly
- never reconstructs text from chunk[] data
- preserves detected word start times
- conservatively repairs zero/near-zero word ends
- groups words by punctuation, pauses, length, word count and duration
- extends display time only into available space (never overlaps next cue)
- produces translation-friendly two-line SRT
- validates output and can write a JSON diagnostics report

No third-party Python packages required.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, Optional


@dataclass
class Word:
    text: str
    start: float
    end: float
    original_end: float


@dataclass
class Cue:
    start: float
    speech_end: float
    end: float
    words: list[Word]
    text: str = ""


PROFILES = {
    # Best default when this SRT will be translated. Longer phrase units,
    # slower turnover and more room for expansion into Ukrainian/etc.
    "translation": {
        "max_chars": 88,
        "max_words": 16,
        "max_speech_duration": 7.5,
        "strong_pause": 0.80,
        "soft_pause": 0.48,
        "min_cue_duration": 1.25,
        "max_display_duration": 8.0,
        "tail": 0.45,
        "target_cps": 14.5,
        "line_width": 44,
    },
    # General watching / English subtitles.
    "balanced": {
        "max_chars": 78,
        "max_words": 14,
        "max_speech_duration": 6.5,
        "strong_pause": 0.68,
        "soft_pause": 0.42,
        "min_cue_duration": 1.10,
        "max_display_duration": 7.0,
        "tail": 0.35,
        "target_cps": 16.0,
        "line_width": 42,
    },
    # Faster turnover, closer to spoken phrase boundaries.
    "tight": {
        "max_chars": 68,
        "max_words": 12,
        "max_speech_duration": 5.5,
        "strong_pause": 0.55,
        "soft_pause": 0.34,
        "min_cue_duration": 0.90,
        "max_display_duration": 6.0,
        "tail": 0.25,
        "target_cps": 17.5,
        "line_width": 40,
    },
}


def fatal(msg: str) -> "NoReturn":
    raise SystemExit(f"ERROR: {msg}")


def load_json(path: Path) -> dict:
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        fatal(f"file not found: {path}")
    except json.JSONDecodeError as e:
        fatal(f"invalid JSON: {e}")
    if not isinstance(data, dict):
        fatal("root JSON value is not an object")
    return data


def clean_text(s: object) -> str:
    # Keep Crisper punctuation as emitted; only normalize whitespace.
    return re.sub(r"\s+", " ", str(s or "")).strip()


def read_top_level_words(data: dict) -> tuple[list[Word], dict]:
    raw = data.get("words")
    if not isinstance(raw, list) or not raw:
        fatal('no top-level "words" array found; use CrisperWhisper.cpp v0.2+ with --word-timestamps --json')

    words: list[Word] = []
    skipped = 0
    backwards_input = 0
    previous_start = -math.inf

    for item in raw:
        if not isinstance(item, dict):
            skipped += 1
            continue
        text = clean_text(item.get("word"))
        if not text:
            skipped += 1
            continue
        try:
            start = float(item["start"])
            end = float(item["end"])
        except (KeyError, TypeError, ValueError):
            skipped += 1
            continue
        if not math.isfinite(start) or not math.isfinite(end):
            skipped += 1
            continue
        if start < previous_start:
            backwards_input += 1
        previous_start = start
        if end < start:
            end = start
        words.append(Word(text=text, start=max(0.0, start), end=max(start, end), original_end=end))

    if not words:
        fatal("no usable top-level word entries")
    if backwards_input:
        # Correct ordering only if input is malformed. v0.2 normally never needs this.
        words.sort(key=lambda w: (w.start, w.end))

    meta = {
        "raw_word_entries": len(raw),
        "usable_word_entries": len(words),
        "skipped_word_entries": skipped,
        "backwards_input_starts": backwards_input,
    }
    return words, meta


def repair_word_ends(words: list[Word]) -> dict:
    """
    Repair only unusable alignment ends.

    Important: word starts are never moved. A zero/near-zero word receives a
    tiny end bounded by the next word start. Existing healthy durations are
    untouched. Any microscopic overlap is fixed by shortening the previous end.
    """
    zero_before = sum(1 for w in words if w.end - w.start <= 0.001)
    repaired = 0
    shortened_for_overlap = 0

    for i, w in enumerate(words):
        dur = w.end - w.start
        if dur <= 0.001:
            if i + 1 < len(words):
                next_start = words[i + 1].start
                available = max(0.0, next_start - w.start)
                # Typical aligned words are short. 120 ms is enough to create
                # a valid interval without pretending we know a longer end.
                if available >= 0.05:
                    new_dur = min(0.12, max(0.05, available - 0.01))
                elif available > 0.0:
                    new_dur = max(0.01, available)
                else:
                    new_dur = 0.05
            else:
                new_dur = 0.12
            w.end = w.start + new_dur
            repaired += 1

        if i > 0 and words[i - 1].end > w.start:
            prev = words[i - 1]
            prev.end = max(prev.start, w.start)
            shortened_for_overlap += 1

    zero_after = sum(1 for w in words if w.end - w.start <= 0.001)
    overlaps_after = sum(1 for i in range(1, len(words)) if words[i - 1].end > words[i].start + 1e-9)

    return {
        "zero_or_near_zero_before": zero_before,
        "zero_or_near_zero_repaired": repaired,
        "zero_or_near_zero_after": zero_after,
        "word_overlap_repairs": shortened_for_overlap,
        "word_overlaps_after": overlaps_after,
    }


def sentence_end(text: str) -> bool:
    return bool(re.search(r'[.!?](?:["\'’”)\]]*)$', text))


def soft_end(text: str) -> bool:
    return bool(re.search(r'[,;:](?:["\'’”)\]]*)$', text))


def join_words(words: Iterable[Word]) -> str:
    return " ".join(w.text for w in words).strip()


def speech_span(words: list[Word]) -> float:
    return max(0.0, words[-1].end - words[0].start) if words else 0.0


def make_cue(words: list[Word]) -> Cue:
    text = join_words(words)
    return Cue(
        start=words[0].start,
        speech_end=words[-1].end,
        end=words[-1].end,
        words=list(words),
        text=text,
    )


def build_initial_cues(
    words: list[Word],
    max_chars: int,
    max_words: int,
    max_speech_duration: float,
    strong_pause: float,
    soft_pause: float,
) -> list[Cue]:
    cues: list[Cue] = []
    cur: list[Word] = []

    def flush() -> None:
        nonlocal cur
        if cur:
            cues.append(make_cue(cur))
            cur = []

    for w in words:
        if not cur:
            cur = [w]
            continue

        prev = cur[-1]
        gap = max(0.0, w.start - prev.end)
        candidate = cur + [w]
        cand_text = join_words(candidate)
        cand_span = speech_span(candidate)

        hard_limit = (
            len(cand_text) > max_chars
            or len(candidate) > max_words
            or cand_span > max_speech_duration
        )

        # Natural break before the next word.
        natural_break = False
        if gap >= strong_pause and len(cur) >= 2:
            natural_break = True
        elif sentence_end(prev.text) and len(cur) >= 3 and speech_span(cur) >= 1.0:
            natural_break = True
        elif gap >= soft_pause and soft_end(prev.text) and len(cur) >= 4:
            natural_break = True

        if hard_limit or natural_break:
            flush()
            cur = [w]
        else:
            cur.append(w)

    flush()
    return cues


def merge_tiny_cues(
    cues: list[Cue],
    max_chars: int,
    max_words: int,
    max_speech_duration: float,
    strong_pause: float,
) -> tuple[list[Cue], int]:
    """
    Merge tiny orphan cues when doing so remains synchronized and readable.
    Never bridge a strong silence.
    """
    if len(cues) < 2:
        return cues, 0

    out: list[Cue] = []
    merged = 0

    for cue in cues:
        tiny = len(cue.text) <= 15 or len(cue.words) <= 2 or speech_span(cue.words) < 0.65
        if out and tiny:
            prev = out[-1]
            gap = cue.start - prev.speech_end
            combined_words = prev.words + cue.words
            combined_text = join_words(combined_words)
            combined_span = combined_words[-1].end - combined_words[0].start
            if (
                0.0 <= gap < strong_pause
                and len(combined_text) <= max_chars
                and len(combined_words) <= max_words
                and combined_span <= max_speech_duration
            ):
                out[-1] = make_cue(combined_words)
                merged += 1
                continue
        out.append(cue)

    return out, merged



def merge_for_readability(
    cues: list[Cue],
    *,
    max_chars: int,
    max_words: int,
    max_speech_duration: float,
    target_cps: float,
    strong_pause: float,
) -> tuple[list[Cue], int]:
    """
    Merge adjacent high-CPS cues when the combined cue materially lowers
    reading speed. This reduces rapid subtitle turnover in dense speech.
    """
    if len(cues) < 2:
        return cues, 0

    out: list[Cue] = []
    merged = 0
    i = 0
    while i < len(cues):
        cur = cues[i]

        if i + 1 < len(cues):
            nxt = cues[i + 1]
            cur_dur = max(0.001, cur.speech_end - cur.start)
            cur_cps = len(cur.text) / cur_dur
            gap = max(0.0, nxt.start - cur.speech_end)

            combined_words = cur.words + nxt.words
            combined_text = join_words(combined_words)
            combined_span = combined_words[-1].end - combined_words[0].start
            combined_cps = len(combined_text) / max(0.001, combined_span)

            # Translation profile deliberately permits a slightly wider merged
            # phrase if it prevents a very short, unreadable flash.
            char_cap = max(max_chars, 100)
            word_cap = max(max_words, 20)
            dur_cap = max(max_speech_duration, 8.0)

            if (
                cur_cps > target_cps * 1.45
                and gap < strong_pause
                and len(combined_text) <= char_cap
                and len(combined_words) <= word_cap
                and combined_span <= dur_cap
                and combined_cps < cur_cps * 0.90
            ):
                out.append(make_cue(combined_words))
                merged += 1
                i += 2
                continue

        out.append(cur)
        i += 1

    return out, merged


def readable_required_duration(text: str, min_duration: float, target_cps: float) -> float:
    # Spaces still contribute to reading load, but discount them slightly.
    chars = len(text)
    return max(min_duration, chars / max(1.0, target_cps))


def extend_display_times(
    cues: list[Cue],
    *,
    duration: Optional[float],
    min_cue_duration: float,
    max_display_duration: float,
    tail: float,
    target_cps: float,
    intercue_gap: float = 0.06,
    max_silence_extension: float = 1.25,
) -> dict:
    """
    Keep starts anchored to speech. Extend ends for readability into available
    time, but don't carry a subtitle deep into silence or overlap the next cue.
    """
    cps_over_target = 0
    extended = 0

    for i, cue in enumerate(cues):
        next_start = cues[i + 1].start if i + 1 < len(cues) else duration
        spoken_duration = max(0.0, cue.speech_end - cue.start)
        wanted = max(
            cue.speech_end + tail,
            cue.start + readable_required_duration(cue.text, min_cue_duration, target_cps),
        )

        wanted = min(wanted, cue.start + max_display_duration)
        wanted = min(wanted, cue.speech_end + max_silence_extension)

        if next_start is not None:
            wanted = min(wanted, max(cue.speech_end, next_start - intercue_gap))

        new_end = max(cue.speech_end, wanted)
        if new_end > cue.end + 1e-6:
            extended += 1
        cue.end = new_end

        display = max(0.001, cue.end - cue.start)
        if len(cue.text) / display > target_cps:
            cps_over_target += 1

    # Absolute no-overlap safety pass.
    for i in range(len(cues) - 1):
        limit = cues[i + 1].start - intercue_gap
        if cues[i].end > limit:
            cues[i].end = max(cues[i].speech_end, limit)
        if cues[i].end > cues[i + 1].start:
            cues[i].end = cues[i + 1].start

    return {
        "display_ends_extended": extended,
        "cues_above_target_cps": cps_over_target,
    }


def wrap_two_lines(text: str, width: int) -> str:
    words = text.split()
    if not words:
        return ""

    # Pick the two-line split minimizing the longest line and imbalance.
    if len(text) <= width:
        return text

    best = None
    for i in range(1, len(words)):
        a = " ".join(words[:i])
        b = " ".join(words[i:])
        longest = max(len(a), len(b))
        overflow = max(0, len(a) - width) + max(0, len(b) - width)
        imbalance = abs(len(a) - len(b))
        score = overflow * 20 + longest + imbalance * 0.20
        if best is None or score < best[0]:
            best = (score, a, b)

    assert best is not None
    return best[1] + "\n" + best[2]


def srt_timestamp(seconds: float) -> str:
    ms = max(0, int(round(seconds * 1000.0)))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1_000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(cues: list[Cue], path: Path, line_width: int) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for i, cue in enumerate(cues, 1):
            f.write(f"{i}\n")
            f.write(f"{srt_timestamp(cue.start)} --> {srt_timestamp(cue.end)}\n")
            f.write(wrap_two_lines(cue.text, line_width))
            f.write("\n\n")


def validate(cues: list[Cue]) -> dict:
    backwards = 0
    overlaps = 0
    empty = 0
    nonpositive = 0
    max_duration = 0.0
    max_cps = 0.0

    prev_start = -1.0
    prev_end = -1.0
    for c in cues:
        if c.start < prev_start:
            backwards += 1
        if prev_end > c.start + 1e-9:
            overlaps += 1
        if not c.text.strip():
            empty += 1
        dur = c.end - c.start
        if dur <= 0:
            nonpositive += 1
        max_duration = max(max_duration, dur)
        if dur > 0:
            max_cps = max(max_cps, len(c.text) / dur)
        prev_start = c.start
        prev_end = c.end

    return {
        "cue_count": len(cues),
        "backwards_cue_starts": backwards,
        "cue_overlaps": overlaps,
        "empty_cues": empty,
        "nonpositive_cue_durations": nonpositive,
        "longest_display_duration": round(max_duration, 3),
        "maximum_cps": round(max_cps, 2),
        "valid": not any((backwards, overlaps, empty, nonpositive)),
    }


def gap_stats(words: list[Word]) -> dict:
    gaps = [max(0.0, words[i].start - words[i - 1].end) for i in range(1, len(words))]
    if not gaps:
        return {"max_word_gap": 0.0, "word_gaps_over_10s": 0}
    return {
        "max_word_gap": round(max(gaps), 3),
        "word_gaps_over_10s": sum(1 for g in gaps if g > 10.0),
        "word_gaps_over_30s": sum(1 for g in gaps if g > 30.0),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Create translation-friendly SRT directly from CrisperWhisper.cpp v0.2+ JSON."
    )
    ap.add_argument("input_json", type=Path)
    ap.add_argument("output_srt", type=Path)
    ap.add_argument(
        "--profile",
        choices=sorted(PROFILES),
        default="translation",
        help="subtitle profile (default: translation)",
    )
    ap.add_argument("--report", type=Path, help="optional JSON diagnostics report")

    # Optional expert overrides.
    ap.add_argument("--max-chars", type=int)
    ap.add_argument("--max-words", type=int)
    ap.add_argument("--max-speech-duration", type=float)
    ap.add_argument("--strong-pause", type=float)
    ap.add_argument("--soft-pause", type=float)
    ap.add_argument("--min-cue-duration", type=float)
    ap.add_argument("--max-display-duration", type=float)
    ap.add_argument("--tail", type=float)
    ap.add_argument("--target-cps", type=float)
    ap.add_argument("--line-width", type=int)
    args = ap.parse_args()

    cfg = dict(PROFILES[args.profile])
    for key in tuple(cfg):
        value = getattr(args, key, None)
        if value is not None:
            cfg[key] = value

    data = load_json(args.input_json)

    if data.get("longform_strategy") != "chunked-lcs":
        print(
            f'WARNING: longform_strategy is {data.get("longform_strategy")!r}; '
            "this converter is optimized for corrected v0.2+ chunked-lcs output.",
            file=sys.stderr,
        )

    words, input_meta = read_top_level_words(data)
    repair_meta = repair_word_ends(words)

    initial = build_initial_cues(
        words,
        max_chars=cfg["max_chars"],
        max_words=cfg["max_words"],
        max_speech_duration=cfg["max_speech_duration"],
        strong_pause=cfg["strong_pause"],
        soft_pause=cfg["soft_pause"],
    )
    cues, tiny_merged = merge_tiny_cues(
        initial,
        max_chars=cfg["max_chars"],
        max_words=cfg["max_words"],
        max_speech_duration=cfg["max_speech_duration"],
        strong_pause=cfg["strong_pause"],
    )

    cues, readability_merged = merge_for_readability(
        cues,
        max_chars=cfg["max_chars"],
        max_words=cfg["max_words"],
        max_speech_duration=cfg["max_speech_duration"],
        target_cps=cfg["target_cps"],
        strong_pause=cfg["strong_pause"],
    )

    duration = data.get("duration")
    try:
        duration = float(duration) if duration is not None else None
    except (TypeError, ValueError):
        duration = None

    display_meta = extend_display_times(
        cues,
        duration=duration,
        min_cue_duration=cfg["min_cue_duration"],
        max_display_duration=cfg["max_display_duration"],
        tail=cfg["tail"],
        target_cps=cfg["target_cps"],
    )

    validation = validate(cues)
    if not validation["valid"]:
        fatal(f"validation failed: {validation}")

    args.output_srt.parent.mkdir(parents=True, exist_ok=True)
    write_srt(cues, args.output_srt, cfg["line_width"])

    report = {
        "input": str(args.input_json),
        "output": str(args.output_srt),
        "profile": args.profile,
        "config": cfg,
        "source": {
            "language": data.get("language"),
            "mode": data.get("mode"),
            "longform_strategy": data.get("longform_strategy"),
            "duration": duration,
            "processing_time": data.get("processing_time"),
        },
        "input_words": input_meta,
        "word_timing_repairs": repair_meta,
        "gap_diagnostics": gap_stats(words),
        "segmentation": {
            "initial_cues": len(initial),
            "tiny_cues_merged": tiny_merged,
            "readability_cues_merged": readability_merged,
            "final_cues": len(cues),
        },
        "display_timing": display_meta,
        "validation": validation,
    }

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
            f.write("\n")

    print(f"Profile:                    {args.profile}")
    print(f"Top-level words:            {len(words)}")
    print(f"Zero/near-zero repaired:    {repair_meta['zero_or_near_zero_repaired']}")
    print(f"Word overlaps after repair: {repair_meta['word_overlaps_after']}")
    print(f"Initial cues:               {len(initial)}")
    print(f"Tiny cues merged:           {tiny_merged}")
    print(f"Readability cues merged:    {readability_merged}")
    print(f"Final cues:                 {len(cues)}")
    print(f"Longest cue:                {validation['longest_display_duration']:.2f}s")
    print(f"Maximum CPS:                {validation['maximum_cps']:.2f}")
    print(f"Cue overlaps:               {validation['cue_overlaps']}")
    print("Validation:                 PASSED")
    print(f"Created:                    {args.output_srt}")
    if args.report:
        print(f"Report:                     {args.report}")


if __name__ == "__main__":
    main()
