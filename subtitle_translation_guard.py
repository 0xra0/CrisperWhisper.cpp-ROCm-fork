#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, re, statistics
from pathlib import Path

TS = re.compile(
    r"(\d{2}):(\d{2}):(\d{2}),(\d{3})\s*-->\s*"
    r"(\d{2}):(\d{2}):(\d{2}),(\d{3})"
)

def sec(g):
    h,m,s,ms=map(int,g)
    return h*3600+m*60+s+ms/1000

def parse_srt(path: Path):
    text=path.read_text(encoding="utf-8-sig")
    out=[]
    for block in re.split(r"\n\s*\n", text.strip()):
        lines=block.splitlines()
        if not lines:
            continue
        j=1 if lines[0].strip().isdigit() else 0
        if len(lines)<=j:
            continue
        m=TS.fullmatch(lines[j].strip())
        if not m:
            continue
        g=m.groups()
        out.append({
            "start":sec(g[:4]),
            "end":sec(g[4:]),
            "text":" ".join(x.strip() for x in lines[j+1:] if x.strip())
        })
    return out


def normalized_copy_text(text: str) -> str:
    # Ignore harmless whitespace/case differences when looking for source text
    # that passed through untranslated. Keep punctuation/wording otherwise: a
    # real translation should not be byte-for-byte the same sentence.
    return " ".join(text.split()).casefold()


def copythrough_stats(source: str, translated: str):
    if not source.strip() or normalized_copy_text(source) != normalized_copy_text(translated):
        return None

    words = re.findall(r"[^\W\d_]+(?:['’\-][^\W\d_]+)?", source, flags=re.UNICODE)
    letters = sum(ch.isalpha() for ch in source)

    # Do not treat short labels, acronyms, model names, or brands as failures.
    # A substantial sentence fragment is only a candidate here; final selection
    # below additionally requires either a consecutive run or a long sentence.
    if len(words) < 3 or letters < 12:
        return None

    return {"word_count": len(words), "letter_count": letters}

def main():
    ap=argparse.ArgumentParser(description="Validate a translated SRT against its source SRT before post-processing.")
    ap.add_argument("source")
    ap.add_argument("translated")
    ap.add_argument("--report")
    args=ap.parse_args()

    src=parse_srt(Path(args.source))
    dst=parse_srt(Path(args.translated))

    timing_mismatch=[]
    for i,(a,b) in enumerate(zip(src,dst),1):
        if abs(a["start"]-b["start"])>.002 or abs(a["end"]-b["end"])>.002:
            timing_mismatch.append(i)

    suspects=[]
    short_fragment_ratio_notes=[]
    ratios=[]
    copy_candidates=[]
    for i,(a,b) in enumerate(zip(src,dst),1):
        sl=len(a["text"])
        tl=len(b["text"])
        ratio=tl/max(1,sl)
        ratios.append(ratio)
        # Large relative expansion is only a strong alignment signal when the
        # translated cue is also substantial. Tiny source fragments such as
        # "The" -> "Кількість" can have a 3x character ratio while still being
        # perfectly aligned with the next cue. Keep those as informational notes.
        severe=(ratio>=2.5 and tl>=45) or (ratio>=3.0 and sl>=12 and tl>=24) or (sl<=20 and tl>=55)
        if severe:
            suspects.append({
                "cue":i,
                "start":a["start"],
                "end":a["end"],
                "source_chars":sl,
                "translated_chars":tl,
                "char_ratio":round(ratio,2),
                "source":a["text"],
                "translated":b["text"],
            })
        elif ratio>=3.0:
            short_fragment_ratio_notes.append({
                "cue":i,
                "start":a["start"],
                "end":a["end"],
                "source_chars":sl,
                "translated_chars":tl,
                "char_ratio":round(ratio,2),
                "source":a["text"],
                "translated":b["text"],
            })

        copy_stats=copythrough_stats(a["text"], b["text"])
        if copy_stats:
            copy_candidates.append((i, a, b, copy_stats))

    # Exact source==target is not automatically wrong: names, acronyms and
    # product/model labels may legitimately stay unchanged. Flag substantial
    # candidates only when they form a consecutive run (very strong signal that
    # a passage was skipped) or when one standalone cue is sentence-sized.
    candidate_by_cue={i:(a,b,stats) for i,a,b,stats in copy_candidates}
    suspicious_copy_cues=set()
    candidate_indices=sorted(candidate_by_cue)
    run=[]
    for cue in candidate_indices + [None]:
        if cue is not None and (not run or cue == run[-1] + 1):
            run.append(cue)
            continue
        if len(run) >= 2:
            suspicious_copy_cues.update(run)
        run=[] if cue is None else [cue]

    for cue,(a,b,stats) in candidate_by_cue.items():
        if stats["word_count"] >= 7 and stats["letter_count"] >= 30:
            suspicious_copy_cues.add(cue)

    copythrough_suspects=[]
    for cue in sorted(suspicious_copy_cues):
        a,b,stats=candidate_by_cue[cue]
        copythrough_suspects.append({
            "cue":cue,
            "start":a["start"],
            "end":a["end"],
            "source_chars":len(a["text"]),
            "word_count":stats["word_count"],
            "source":a["text"],
            "translated":b["text"],
        })

    # Heuristic verdict: timing structure itself can be perfect while translated
    # content is shifted across neighboring indices. Severe expansion patterns
    # are therefore treated as alignment-risk signals, not proof by themselves.
    widespread_alignment=len(suspects)>=max(12, int(len(src)*0.03))
    widespread_copythrough=len(copythrough_suspects)>=max(12, int(len(src)*0.03))

    if len(src)!=len(dst) or timing_mismatch:
        verdict="FAIL"
        reason="cue count or timestamps changed"
    elif widespread_alignment or widespread_copythrough:
        verdict="FAIL"
        if widespread_alignment and widespread_copythrough:
            reason="widespread alignment risk and untranslated/copy-through cues"
        elif widespread_copythrough:
            reason="widespread untranslated/copy-through cues"
        else:
            reason="widespread cue-content alignment risk"
    elif suspects and copythrough_suspects:
        verdict="WARN"
        reason="localized alignment risk and untranslated/copy-through cues"
    elif copythrough_suspects:
        verdict="WARN"
        reason="untranslated/copy-through cues detected"
    elif suspects:
        verdict="WARN"
        reason="localized cue-content alignment risk"
    else:
        verdict="PASS"
        reason="no strong structural or copy-through warning detected"

    result={
        "source_cues":len(src),
        "translated_cues":len(dst),
        "timing_mismatch_count":len(timing_mismatch),
        "timing_mismatch_cues":timing_mismatch[:100],
        "median_translation_char_ratio":round(statistics.median(ratios),2) if ratios else None,
        "p90_translation_char_ratio":round(sorted(ratios)[int(.9*(len(ratios)-1))],2) if ratios else None,
        "maximum_translation_char_ratio":round(max(ratios),2) if ratios else None,
        "strong_alignment_risk_cues":len(suspects),
        "suspects":suspects,
        "short_fragment_ratio_notes":short_fragment_ratio_notes,
        "unchanged_copythrough_cues":len(copythrough_suspects),
        "unchanged_copythrough_suspects":copythrough_suspects,
        "verdict":verdict,
        "reason":reason,
    }

    print(f"Source cues:                  {len(src)}")
    print(f"Translated cues:              {len(dst)}")
    print(f"Timestamp mismatches:         {len(timing_mismatch)}")
    print(f"Median translation ratio:     {result['median_translation_char_ratio']}")
    print(f"P90 translation ratio:        {result['p90_translation_char_ratio']}")
    print(f"Strong alignment-risk cues:   {len(suspects)}")
    print(f"Short-fragment ratio notes:   {len(short_fragment_ratio_notes)}")
    print(f"Unchanged/copy-through cues:  {len(copythrough_suspects)}")
    print(f"Verdict:                      {verdict}")
    print(f"Reason:                       {reason}")

    if args.report:
        Path(args.report).write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
        print(f"Report:                       {args.report}")

    raise SystemExit(0 if verdict=="PASS" else 2 if verdict=="FAIL" else 1)

if __name__=="__main__":
    main()
