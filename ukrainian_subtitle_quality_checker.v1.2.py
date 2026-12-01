#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

VERSION = "1.2"
PROMPT_VERSION = "ukqa-v1"

TS_RE = re.compile(
    r"(?P<h1>\d{2}):(?P<m1>\d{2}):(?P<s1>\d{2}),(?P<ms1>\d{3})\s*-->\s*"
    r"(?P<h2>\d{2}):(?P<m2>\d{2}):(?P<s2>\d{2}),(?P<ms2>\d{3})"
)
CYR_RE = re.compile(r"[А-Яа-яІіЇїЄєҐґ]")
LAT_RE = re.compile(r"[A-Za-z]")
WORD_RE = re.compile(r"[A-Za-zА-Яа-яІіЇїЄєҐґ0-9][A-Za-zА-Яа-яІіЇїЄєҐґ0-9'’\-]*")

# Short brand/model/name-like strings that are legitimate unchanged Ukrainian subtitles.
SAFE_SHORT_COPY_RE = re.compile(r"^(?:[A-Z0-9][A-Z0-9 .+/_\-]{0,24}|WD-40|CO2|CO₂|Yanmar|Kirovets)$", re.I)

# Common English function words are useful for catching accidental English leakage.
ENGLISH_FUNCTION_WORDS = {
    "the", "and", "that", "this", "with", "from", "have", "will", "would", "could",
    "should", "there", "here", "what", "when", "where", "which", "because", "about",
    "into", "inside", "outside", "before", "after", "just", "really", "maybe", "still",
}

@dataclass
class Cue:
    number: int
    start: float
    end: float
    timestamp: str
    text: str


def _sec(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def parse_srt(path: Path) -> list[Cue]:
    text = path.read_text(encoding="utf-8-sig")
    out: list[Cue] = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = block.splitlines()
        if not lines:
            continue
        pos = 0
        if lines[0].strip().isdigit():
            number = int(lines[0].strip())
            pos = 1
        else:
            number = len(out) + 1
        if pos >= len(lines):
            continue
        m = TS_RE.fullmatch(lines[pos].strip())
        if not m:
            continue
        g = m.groupdict()
        out.append(
            Cue(
                number=number,
                start=_sec(g["h1"], g["m1"], g["s1"], g["ms1"]),
                end=_sec(g["h2"], g["m2"], g["s2"], g["ms2"]),
                timestamp=lines[pos].strip(),
                text=" ".join(x.strip() for x in lines[pos + 1 :] if x.strip()),
            )
        )
    return out


def norm_text(s: str) -> str:
    s = s.casefold().replace("’", "'")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def words(s: str) -> list[str]:
    return WORD_RE.findall(s)


def substantial_copy(src: str, dst: str) -> bool:
    a, b = norm_text(src), norm_text(dst)
    if not a or a != b:
        return False
    wc = len(words(src))
    if SAFE_SHORT_COPY_RE.fullmatch(src.strip()):
        return False
    return len(src.strip()) >= 28 or wc >= 5


def issue(cue: Cue, code: str, severity: str, message: str, *, source: str = "deterministic", suggestion: str | None = None) -> dict[str, Any]:
    d: dict[str, Any] = {
        "cue": cue.number,
        "start": cue.start,
        "end": cue.end,
        "timestamp": cue.timestamp,
        "severity": severity,
        "code": code,
        "source": source,
        "message": message,
        "text": cue.text,
    }
    if suggestion:
        d["suggested_uk"] = suggestion
    return d


def deterministic_scan(src: list[Cue], dst: list[Cue]) -> tuple[list[dict[str, Any]], set[int]]:
    issues: list[dict[str, Any]] = []
    suspicious: set[int] = set()

    for s, t in zip(src, dst):
        txt = t.text.strip()
        src_txt = s.text.strip()
        w = words(txt)

        if substantial_copy(src_txt, txt):
            issues.append(issue(t, "UNCHANGED_SOURCE", "high", "Translation is substantially identical to the source text."))
            suspicious.add(t.number)

        # Foreign/English leakage: require enough alphabetic material so model names do not trip it.
        alpha = [ch for ch in txt if ch.isalpha()]
        if len(alpha) >= 18:
            latin = len(LAT_RE.findall(txt))
            cyr = len(CYR_RE.findall(txt))
            latin_ratio = latin / max(1, latin + cyr)
            english_hits = sum(1 for token in (x.casefold() for x in w) if token in ENGLISH_FUNCTION_WORDS)
            if latin_ratio >= 0.55 or english_hits >= 3:
                issues.append(issue(t, "FOREIGN_OR_ENGLISH_LEAK", "high", f"Target contains unusually much Latin/English text (Latin ratio {latin_ratio:.2f})."))
                suspicious.add(t.number)

        # Exact adjacent repeated word, excluding common deliberate discourse repeats.
        lower_words = [x.casefold() for x in w]
        for a, b in zip(lower_words, lower_words[1:]):
            if a == b and len(a) >= 3 and len(lower_words) > 3 and a not in {"так", "ні", "дуже", "ще"}:
                issues.append(issue(t, "REPEATED_WORD", "medium", f"Repeated adjacent word: “{a}”."))
                suspicious.add(t.number)
                break

        # Typical model self-repair artifact: "що, можливо, що" / duplicate conjunction within a tiny span.
        if re.search(r"\bщо\b[^.!?]{0,12}\bщо\b", txt, flags=re.I):
            issues.append(issue(t, "DUPLICATE_CONJUNCTION", "medium", "Possible duplicated conjunction/clause restart around “що … що”."))
            suspicious.add(t.number)

        # Basic bracket/quote damage. Avoid treating Ukrainian apostrophes as quotes.
        pairs = [("(", ")"), ("[", "]"), ("{", "}")]
        if any(txt.count(a) != txt.count(b) for a, b in pairs):
            issues.append(issue(t, "UNBALANCED_BRACKETS", "medium", "Unbalanced brackets in translated cue."))
            suspicious.add(t.number)

        if re.search(r"[!?.,]{4,}", txt):
            issues.append(issue(t, "PUNCTUATION_ARTIFACT", "low", "Suspicious repeated punctuation."))
            suspicious.add(t.number)

    # Cross-cue duplicate continuation: identical substantial target on adjacent differing sources.
    for i in range(len(dst) - 1):
        a, b = dst[i], dst[i + 1]
        if norm_text(a.text) == norm_text(b.text) and len(a.text.strip()) >= 24 and norm_text(src[i].text) != norm_text(src[i + 1].text):
            issues.append(issue(b, "ADJACENT_DUPLICATE_TRANSLATION", "high", f"Same substantial Ukrainian text as previous cue {a.number}, despite different source text."))
            suspicious.update({a.number, b.number})

    # Neighbor context around deterministic suspects helps the LLM judge broken cross-cue grammar.
    expanded = set(suspicious)
    nums = {c.number for c in dst}
    for n in list(suspicious):
        for d in (-2, -1, 1, 2):
            if n + d in nums:
                expanded.add(n + d)
    return issues, expanded


def chunks(seq: list[int], size: int) -> Iterable[list[int]]:
    for i in range(0, len(seq), size):
        yield seq[i : i + size]


def _json_from_text(text: str) -> Any:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
        text = re.sub(r"\s*```$", "", text)

    # Fast path: perfect JSON.
    first_error: json.JSONDecodeError | None = None
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        first_error = exc

    # Models occasionally emit a valid JSON array and then append another array,
    # prose, or a stray token. json.loads() rejects that with "Extra data" even
    # though the first array is perfectly usable. raw_decode() intentionally
    # accepts the first complete JSON value and ignores trailing junk.
    decoder = json.JSONDecoder()
    starts = [i for i, ch in enumerate(text) if ch == "["]
    last_error: json.JSONDecodeError | None = first_error
    for start in starts:
        try:
            value, _end = decoder.raw_decode(text[start:])
            if isinstance(value, list):
                return value
        except json.JSONDecodeError as exc:
            last_error = exc

    # Keep a precise JSONDecodeError for the caller. The recovery layer will
    # split this batch into smaller requests rather than guessing how to repair
    # syntactically broken model output.
    if last_error is not None:
        raise last_error
    raise json.JSONDecodeError("No JSON array found", text, 0)


def ollama_request(endpoint: str, model: str, system: str, user: str, timeout: int, max_tokens: int) -> list[dict[str, Any]]:
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
        "reasoning_effort": "none",
    }
    req = Request(endpoint, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json", "Authorization": "Bearer local"}, method="POST")
    with urlopen(req, timeout=timeout) as r:
        payload = json.loads(r.read().decode("utf-8"))
    content = payload["choices"][0]["message"]["content"]
    parsed = _json_from_text(content)
    if not isinstance(parsed, list):
        raise ValueError("model response is not a JSON array")
    return [x for x in parsed if isinstance(x, dict)]


def build_review_prompt(src: list[Cue], dst: list[Cue], targets: list[int], context_radius: int) -> str:
    by_num_src = {c.number: c for c in src}
    by_num_dst = {c.number: c for c in dst}
    all_nums = sorted(by_num_src)
    wanted: set[int] = set()
    target_set = set(targets)
    for n in targets:
        for d in range(-context_radius, context_radius + 1):
            if n + d in by_num_src:
                wanted.add(n + d)

    lines = [
        "Review ONLY the TARGET cues listed below. Neighbor cues are read-only context.",
        "Compare source meaning with Ukrainian and also inspect grammar across cue boundaries.",
        "Flag only real problems: mistranslation, omitted/additional meaning, untranslated text, broken Ukrainian grammar, clearly unnatural wording, wrong technical term, or cross-cue agreement/continuation error.",
        "Do NOT flag harmless stylistic alternatives or subtitle sentence fragments that are correct when read with neighbors.",
        "Return JSON ARRAY ONLY. For good targets return [].",
        "Each issue object must be: {\"cue\":integer,\"severity\":\"high\"|\"medium\"|\"low\",\"categories\":[...],\"explanation\":\"...\",\"suggested_uk\":\"...\"}.",
        "suggested_uk must rewrite only that cue, preserving its role in the surrounding sentence.",
        "",
        "TARGET CUES: " + ", ".join(map(str, targets)),
        "",
    ]
    for n in all_nums:
        if n not in wanted:
            continue
        marker = "TARGET" if n in target_set else "CONTEXT"
        lines.append(f"[{marker} cue={n}]")
        lines.append(f"EN: {by_num_src[n].text}")
        lines.append(f"UK: {by_num_dst[n].text}")
    return "\n".join(lines)


def cache_key(model: str, targets: list[int], src: list[Cue], dst: list[Cue], radius: int) -> str:
    by_s = {c.number: c.text for c in src}
    by_d = {c.number: c.text for c in dst}
    wanted: set[int] = set()
    for n in targets:
        for d in range(-radius, radius + 1):
            if n + d in by_s and n + d in by_d:
                wanted.add(n + d)
    material = {
        "prompt": PROMPT_VERSION,
        "model": model,
        "targets": targets,
        "radius": radius,
        "src": {str(n): by_s[n] for n in sorted(wanted)},
        "dst": {str(n): by_d[n] for n in sorted(wanted)},
    }
    return hashlib.sha256(json.dumps(material, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def load_cache(path: Path | None) -> dict[str, Any]:
    if not path or not path.exists():
        return {}
    try:
        x = json.loads(path.read_text(encoding="utf-8"))
        return x if isinstance(x, dict) else {}
    except Exception:
        return {}


def save_cache(path: Path | None, data: dict[str, Any]) -> None:
    if path:
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Ukrainian subtitle quality checker. Never modifies the SRT files.")
    ap.add_argument("source", help="Source-language SRT (usually English)")
    ap.add_argument("translated", help="Ukrainian SRT")
    ap.add_argument("--report", help="JSON report path (default: <translated>.ukqa.json)")
    ap.add_argument("--llm-mode", choices=("off", "suspects", "all"), default="all", help="LLM review scope; default: all")
    ap.add_argument("--endpoint", default="http://127.0.0.1:11434/v1/chat/completions")
    ap.add_argument("--model", default="gemma4-hauhau-uk")
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--context-radius", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--max-tokens", type=int, default=1800)
    ap.add_argument("--json-split-min", type=int, default=1, help="On malformed LLM JSON, recursively split the failed batch down to this many cues (default: 1)")
    ap.add_argument("--cache", help="Optional JSON cache for LLM review batches")
    ap.add_argument("--only-medium-high", action="store_true", help="Omit low-severity LLM issues from final issue count")
    args = ap.parse_args()

    src = parse_srt(Path(args.source))
    dst = parse_srt(Path(args.translated))
    report_path = Path(args.report) if args.report else Path(args.translated).with_suffix(Path(args.translated).suffix + ".ukqa.json")

    if len(src) != len(dst):
        result = {
            "version": VERSION,
            "verdict": "INCOMPLETE",
            "reason": "source/translated cue count mismatch; run structural guard first",
            "source_cues": len(src),
            "translated_cues": len(dst),
        }
        report_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Source cues:                  {len(src)}")
        print(f"Translated cues:              {len(dst)}")
        print("Verdict:                      INCOMPLETE")
        print("Reason:                       source/translated cue count mismatch; run structural guard first")
        print(f"Report:                       {report_path}")
        return 2

    deterministic, suspect_nums = deterministic_scan(src, dst)
    src_by_num = {c.number: c for c in src}
    dst_by_num = {c.number: c for c in dst}

    llm_issues: list[dict[str, Any]] = []
    llm_errors: list[dict[str, Any]] = []
    checked: list[int] = []
    cache_path = Path(args.cache) if args.cache else None
    llm_cache = load_cache(cache_path)

    if args.llm_mode != "off":
        if args.llm_mode == "all":
            targets = [c.number for c in dst if c.text.strip()]
        else:
            targets = sorted(suspect_nums)

        system = (
            "You are a strict Ukrainian subtitle QA reviewer. Evaluate fidelity to the source and natural contemporary Ukrainian. "
            "Context is for interpretation only. Preserve subtitle cue boundaries in suggestions. Do not translate or rewrite good cues. "
            "Output valid JSON only, with no markdown and no commentary."
        )

        root_batches = list(chunks(targets, max(1, args.batch_size)))
        total_batches = len(root_batches)
        split_floor = max(1, args.json_split_min)

        suppressed_self_confirming = 0

        def consume_rows(batch: list[int], rows: list[dict[str, Any]]) -> None:
            nonlocal suppressed_self_confirming
            checked.extend(batch)
            for row in rows:
                try:
                    n = int(row.get("cue"))
                except Exception:
                    continue
                if n not in batch:
                    continue

                suggested_uk = str(row.get("suggested_uk", "")).strip()
                current_uk = dst_by_num[n].text if n in dst_by_num else ""

                # A QA finding is not actionable when the model's own proposed
                # correction is the same as the current translation. This commonly
                # happens with bad/ambiguous ASR source text: the explanation sounds
                # cautious, but suggested_uk actually confirms the existing Ukrainian.
                # Apply this after cache lookup too, so existing caches remain valid.
                if suggested_uk and current_uk and norm_text(suggested_uk) == norm_text(current_uk):
                    suppressed_self_confirming += 1
                    continue

                sev = str(row.get("severity", "medium")).lower()
                if sev not in {"high", "medium", "low"}:
                    sev = "medium"
                if args.only_medium_high and sev == "low":
                    continue
                llm_issues.append({
                    "cue": n,
                    "start": dst_by_num[n].start if n in dst_by_num else None,
                    "end": dst_by_num[n].end if n in dst_by_num else None,
                    "severity": sev,
                    "code": "LLM_QUALITY",
                    "source": "llm",
                    "categories": row.get("categories", []),
                    "message": str(row.get("explanation", "")).strip(),
                    "source_text": src_by_num[n].text if n in src_by_num else "",
                    "text": current_uk,
                    "suggested_uk": suggested_uk,
                })

        def review_batch(batch: list[int], *, root_batch: list[int]) -> None:
            key = cache_key(args.model, batch, src, dst, max(0, args.context_radius))
            try:
                if key in llm_cache:
                    rows = llm_cache[key]
                    if not isinstance(rows, list):
                        raise ValueError("cached model response is not a JSON array")
                else:
                    prompt = build_review_prompt(src, dst, batch, max(0, args.context_radius))
                    rows = ollama_request(args.endpoint, args.model, system, prompt, max(1, args.timeout), max(256, args.max_tokens))
                    llm_cache[key] = rows
                    save_cache(cache_path, llm_cache)
                consume_rows(batch, rows)
                return
            except (json.JSONDecodeError, ValueError) as e:
                # Bad JSON is a model-format problem, not a provider outage.
                # Smaller target sets produce much shorter JSON and are much less
                # likely to be truncated/malformed. Split recursively and preserve
                # every successful child in the normal cache.
                if len(batch) > split_floor:
                    mid = len(batch) // 2
                    left, right = batch[:mid], batch[mid:]
                    print(
                        f"Malformed JSON for cues {batch[0]}-{batch[-1]} ({type(e).__name__}: {e}); "
                        f"splitting to {len(left)}+{len(right)} cues...",
                        flush=True,
                    )
                    review_batch(left, root_batch=root_batch)
                    review_batch(right, root_batch=root_batch)
                    return
                llm_errors.append({
                    "batch": batch,
                    "root_batch": root_batch,
                    "error": f"{type(e).__name__}: {e}",
                })
                return
            except (HTTPError, URLError, TimeoutError, KeyError) as e:
                # Network/provider failures are not improved by recursively fanning
                # out requests. Record the batch once and leave the report partial.
                llm_errors.append({
                    "batch": batch,
                    "root_batch": root_batch,
                    "error": f"{type(e).__name__}: {e}",
                })
                return

        for bi, batch in enumerate(root_batches, 1):
            review_batch(batch, root_batch=batch)
            print(f"QA batches:                    {bi}/{total_batches}", end="\r", flush=True)
        if total_batches:
            print(" " * 72, end="\r")

    # De-duplicate deterministic + LLM findings by (cue, code, message), preserving both sources when distinct.
    all_issues: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for row in deterministic + llm_issues:
        k = (row.get("cue"), row.get("code"), row.get("message"))
        if k not in seen:
            seen.add(k)
            all_issues.append(row)

    counts = {"high": 0, "medium": 0, "low": 0}
    for row in all_issues:
        sev = row.get("severity")
        if sev in counts:
            counts[sev] += 1

    if llm_errors:
        verdict = "INCOMPLETE"
        reason = "one or more LLM QA batches failed; report is partial"
    elif counts["high"] or counts["medium"]:
        verdict = "WARN"
        reason = "translation-quality issues need review"
    else:
        verdict = "PASS"
        reason = "no medium/high Ukrainian quality issue detected"

    result = {
        "version": VERSION,
        "source_cues": len(src),
        "translated_cues": len(dst),
        "llm_mode": args.llm_mode,
        "llm_model": args.model if args.llm_mode != "off" else None,
        "llm_checked_cues": len(set(checked)),
        "llm_failed_batches": llm_errors,
        "deterministic_issue_count": len(deterministic),
        "suppressed_self_confirming_llm_issues": suppressed_self_confirming if args.llm_mode != "off" else 0,
        "quality_issue_count": len(all_issues),
        "severity_counts": counts,
        "issues": sorted(all_issues, key=lambda x: (int(x.get("cue", 0)), {"high": 0, "medium": 1, "low": 2}.get(str(x.get("severity")), 9))),
        "verdict": verdict,
        "reason": reason,
    }
    report_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Source cues:                  {len(src)}")
    print(f"Translated cues:              {len(dst)}")
    print(f"Deterministic QA issues:      {len(deterministic)}")
    if args.llm_mode != "off":
        print(f"LLM-reviewed cues:            {len(set(checked))}")
        print(f"LLM failed batches:           {len(llm_errors)}")
        print(f"Self-confirming LLM issues:     {suppressed_self_confirming}")
    print(f"High-severity issues:         {counts['high']}")
    print(f"Medium-severity issues:       {counts['medium']}")
    print(f"Low-severity issues:          {counts['low']}")
    print(f"Verdict:                      {verdict}")
    print(f"Reason:                       {reason}")
    print(f"Report:                       {report_path}")

    return 0 if verdict == "PASS" else 1 if verdict == "WARN" else 2


if __name__ == "__main__":
    raise SystemExit(main())
