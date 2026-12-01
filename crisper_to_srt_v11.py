#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, math, re, sys
from dataclasses import dataclass
from pathlib import Path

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
    "translation": {
        "max_chars": 88,
        "max_words": 16,
        "max_speech_duration": 7.5,
        "strong_pause": 0.80,
        "soft_pause": 0.48,
        "min_cue_duration": 1.25,
        "max_display_duration": 9.0,
        "tail": 0.45,
        "target_cps": 14.5,
        "hard_cps": 22.0,
        "line_width": 44,
        "max_silence_extension": 2.50,
        "intercue_gap": 0.06,
    },
    "balanced": {
        "max_chars": 78,
        "max_words": 14,
        "max_speech_duration": 6.5,
        "strong_pause": 0.68,
        "soft_pause": 0.42,
        "min_cue_duration": 1.10,
        "max_display_duration": 8.0,
        "tail": 0.35,
        "target_cps": 16.0,
        "hard_cps": 24.0,
        "line_width": 42,
        "max_silence_extension": 2.0,
        "intercue_gap": 0.06,
    },
    "tight": {
        "max_chars": 68,
        "max_words": 12,
        "max_speech_duration": 5.5,
        "strong_pause": 0.55,
        "soft_pause": 0.34,
        "min_cue_duration": 0.90,
        "max_display_duration": 7.0,
        "tail": 0.25,
        "target_cps": 17.5,
        "hard_cps": 26.0,
        "line_width": 40,
        "max_silence_extension": 1.5,
        "intercue_gap": 0.05,
    },
}

def fatal(msg):
    raise SystemExit(f"ERROR: {msg}")

def load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        fatal(f"file not found: {path}")
    except json.JSONDecodeError as e:
        fatal(f"invalid JSON: {e}")

def clean_text(s):
    return re.sub(r"\s+", " ", str(s or "")).strip()

def read_words(data):
    raw = data.get("words")
    if not isinstance(raw, list) or not raw:
        fatal('missing top-level "words" array')
    words = []
    skipped = 0
    backwards = 0
    prev_start = -math.inf
    for x in raw:
        if not isinstance(x, dict):
            skipped += 1; continue
        text = clean_text(x.get("word"))
        if not text:
            skipped += 1; continue
        try:
            start = float(x["start"]); end = float(x["end"])
        except Exception:
            skipped += 1; continue
        if not (math.isfinite(start) and math.isfinite(end)):
            skipped += 1; continue
        start = max(0.0, start)
        if end < start: end = start
        if start < prev_start: backwards += 1
        prev_start = start
        words.append(Word(text, start, end, end))
    if backwards:
        words.sort(key=lambda w: (w.start, w.end))
    return words, {
        "raw_word_entries": len(raw),
        "usable_word_entries": len(words),
        "skipped_word_entries": skipped,
        "backwards_input_starts": backwards,
    }

def repair_word_ends(words):
    zero_before = sum((w.end-w.start) <= .001 for w in words)
    attempted = 0
    effective = 0
    overlap_repairs = 0

    for i, w in enumerate(words):
        if w.end - w.start <= .001:
            attempted += 1
            next_start = words[i+1].start if i+1 < len(words) else w.start + .12
            avail = max(0.0, next_start - w.start)
            if avail >= .05:
                dur = min(.12, max(.05, avail - .01))
            elif avail > .0:
                dur = max(.005, avail)
            else:
                dur = .005
            w.end = w.start + dur
            if w.end - w.start > .001:
                effective += 1

        if i > 0 and words[i-1].end > w.start:
            words[i-1].end = max(words[i-1].start, w.start)
            overlap_repairs += 1

    zero_after = sum((w.end-w.start) <= .001 for w in words)
    overlaps_after = sum(words[i-1].end > words[i].start + 1e-9 for i in range(1,len(words)))
    return {
        "zero_or_near_zero_before": zero_before,
        "zero_or_near_zero_attempted": attempted,
        "zero_or_near_zero_effectively_repaired": effective,
        "zero_or_near_zero_after": zero_after,
        "word_overlap_repairs": overlap_repairs,
        "word_overlaps_after": overlaps_after,
    }

def sentence_end(t):
    return bool(re.search(r'[.!?](?:["\'’”)\]]*)$', t))
def soft_end(t):
    return bool(re.search(r'[,;:](?:["\'’”)\]]*)$', t))
def join_words(ws):
    return " ".join(w.text for w in ws).strip()
def span(ws):
    return max(0.0, ws[-1].end-ws[0].start) if ws else 0.0
def make_cue(ws):
    return Cue(ws[0].start, ws[-1].end, ws[-1].end, list(ws), join_words(ws))

def build_initial(words, cfg):
    cues=[]; cur=[]
    def flush():
        nonlocal cur
        if cur:
            cues.append(make_cue(cur)); cur=[]
    for w in words:
        if not cur:
            cur=[w]; continue
        prev=cur[-1]
        gap=max(0.0, w.start-prev.end)
        cand=cur+[w]
        txt=join_words(cand)
        hard=(len(txt)>cfg["max_chars"] or len(cand)>cfg["max_words"] or span(cand)>cfg["max_speech_duration"])
        natural=(gap>=cfg["strong_pause"] and len(cur)>=2) or \
                (sentence_end(prev.text) and len(cur)>=3 and span(cur)>=1.0) or \
                (gap>=cfg["soft_pause"] and soft_end(prev.text) and len(cur)>=4)
        if hard or natural:
            flush(); cur=[w]
        else:
            cur.append(w)
    flush()
    return cues

def merge_tiny(cues, cfg):
    out=[]; n=0
    for c in cues:
        tiny=(len(c.text)<=15 or len(c.words)<=2 or span(c.words)<.65)
        if out and tiny:
            p=out[-1]
            gap=c.start-p.speech_end
            ws=p.words+c.words
            if (0<=gap<cfg["strong_pause"] and len(join_words(ws))<=cfg["max_chars"]
                and len(ws)<=cfg["max_words"] and span(ws)<=cfg["max_speech_duration"]):
                out[-1]=make_cue(ws); n+=1; continue
        out.append(c)
    return out,n

def cue_cps(c):
    d=max(.001,c.end-c.start)
    return len(c.text)/d

def merge_fast_neighbors(cues, cfg):
    """
    Merge adjacent fast cues when the pair is temporally continuous and the
    merged text remains subtitle-sized. This reduces visual flashing.
    """
    out=[]; merged=0
    i=0
    while i < len(cues):
        c=cues[i]
        if i+1 < len(cues):
            n=cues[i+1]
            gap=n.start-c.speech_end
            both_fast=(len(c.text)/max(.001,c.speech_end-c.start) > cfg["target_cps"] or
                       len(n.text)/max(.001,n.speech_end-n.start) > cfg["target_cps"])
            ws=c.words+n.words
            txt=join_words(ws)
            if (both_fast and 0 <= gap <= min(cfg["soft_pause"], .45)
                and len(txt)<=cfg["max_chars"]
                and len(ws)<=cfg["max_words"]
                and span(ws)<=cfg["max_speech_duration"]):
                out.append(make_cue(ws)); merged+=1; i+=2; continue
        out.append(c); i+=1
    return out,merged

def reading_duration(text, target_cps, min_duration):
    return max(min_duration, len(text)/max(1.0,target_cps))

def optimize_display(cues, cfg, duration=None):
    """
    v1.1 adaptive timing:
    - start is immutable
    - first use target CPS
    - borrow only immediately-following silence
    - cap extension into silence
    - never cross next cue
    - if target CPS is impossible, keep sync and report residual CPS
    """
    extended=0
    target_met=0
    hard_exceeded=0
    borrowed_silence_total=0.0

    for i,c in enumerate(cues):
        nxt = cues[i+1].start if i+1<len(cues) else duration
        natural_end = c.speech_end
        desired = c.start + reading_duration(c.text, cfg["target_cps"], cfg["min_cue_duration"])
        desired = max(desired, natural_end + cfg["tail"])
        desired = min(desired, c.start + cfg["max_display_duration"])
        desired = min(desired, natural_end + cfg["max_silence_extension"])

        if nxt is not None:
            hard_limit=max(natural_end, nxt-cfg["intercue_gap"])
            desired=min(desired, hard_limit)

        c.end=max(natural_end, desired)
        if c.end > natural_end + 1e-6:
            extended += 1
            borrowed_silence_total += c.end-natural_end

        cps=cue_cps(c)
        if cps <= cfg["target_cps"] + 1e-9: target_met += 1
        if cps > cfg["hard_cps"] + 1e-9: hard_exceeded += 1

    # absolute safety
    for i in range(len(cues)-1):
        if cues[i].end > cues[i+1].start:
            cues[i].end=max(cues[i].speech_end, cues[i+1].start-cfg["intercue_gap"])
            if cues[i].end > cues[i+1].start:
                cues[i].end=cues[i+1].start

    cps_vals=[cue_cps(c) for c in cues]
    return {
        "display_ends_extended": extended,
        "borrowed_silence_total_seconds": round(borrowed_silence_total,3),
        "cues_at_or_below_target_cps": sum(x<=cfg["target_cps"] for x in cps_vals),
        "cues_above_target_cps": sum(x>cfg["target_cps"] for x in cps_vals),
        "cues_above_hard_cps": sum(x>cfg["hard_cps"] for x in cps_vals),
        "median_cps": round(sorted(cps_vals)[len(cps_vals)//2],2) if cps_vals else 0.0,
        "p90_cps": round(sorted(cps_vals)[min(len(cps_vals)-1,int(len(cps_vals)*.9))],2) if cps_vals else 0.0,
    }

def wrap_two(text,width):
    ws=text.split()
    if len(text)<=width: return text
    best=None
    for i in range(1,len(ws)):
        a=" ".join(ws[:i]); b=" ".join(ws[i:])
        overflow=max(0,len(a)-width)+max(0,len(b)-width)
        score=overflow*20+max(len(a),len(b))+abs(len(a)-len(b))*.2
        if best is None or score<best[0]: best=(score,a,b)
    return best[1]+"\n"+best[2]

def ts(sec):
    ms=max(0,round(sec*1000))
    h,ms=divmod(ms,3600000); m,ms=divmod(ms,60000); s,ms=divmod(ms,1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

def write_srt(cues,path,width):
    with path.open("w",encoding="utf-8",newline="\n") as f:
        for i,c in enumerate(cues,1):
            f.write(f"{i}\n{ts(c.start)} --> {ts(c.end)}\n{wrap_two(c.text,width)}\n\n")

def validate(cues):
    overlaps=sum(cues[i-1].end>cues[i].start+1e-9 for i in range(1,len(cues)))
    backwards=sum(cues[i-1].start>cues[i].start for i in range(1,len(cues)))
    empty=sum(not c.text.strip() for c in cues)
    nonpositive=sum(c.end<=c.start for c in cues)
    cps=[cue_cps(c) for c in cues]
    return {
        "cue_count":len(cues),
        "backwards_cue_starts":backwards,
        "cue_overlaps":overlaps,
        "empty_cues":empty,
        "nonpositive_cue_durations":nonpositive,
        "longest_display_duration":round(max((c.end-c.start for c in cues),default=0),3),
        "maximum_cps":round(max(cps,default=0),2),
        "valid":not any((overlaps,backwards,empty,nonpositive)),
    }

def gap_stats(words):
    gs=[max(0.0,words[i].start-words[i-1].end) for i in range(1,len(words))]
    return {
        "max_word_gap":round(max(gs,default=0.0),3),
        "word_gaps_over_10s":sum(g>10 for g in gs),
        "word_gaps_over_30s":sum(g>30 for g in gs),
    }

def main():
    ap=argparse.ArgumentParser(description="Create translation-friendly SRT from CrisperWhisper.cpp v0.2+ JSON.")
    ap.add_argument("input_json",type=Path)
    ap.add_argument("output_srt",type=Path)
    ap.add_argument("--profile",choices=sorted(PROFILES),default="translation")
    ap.add_argument("--report",type=Path)
    args=ap.parse_args()

    cfg=dict(PROFILES[args.profile])
    data=load_json(args.input_json)
    words,input_meta=read_words(data)
    repair_meta=repair_word_ends(words)

    initial=build_initial(words,cfg)
    cues,tiny=merge_tiny(initial,cfg)
    cues,fast=merge_fast_neighbors(cues,cfg)

    duration=data.get("duration")
    try: duration=float(duration)
    except Exception: duration=None

    display=optimize_display(cues,cfg,duration)
    val=validate(cues)
    if not val["valid"]: fatal(f"validation failed: {val}")

    args.output_srt.parent.mkdir(parents=True,exist_ok=True)
    write_srt(cues,args.output_srt,cfg["line_width"])

    report={
        "input":str(args.input_json),"output":str(args.output_srt),"profile":args.profile,
        "config":cfg,
        "source":{
            "language":data.get("language"),"mode":data.get("mode"),
            "longform_strategy":data.get("longform_strategy"),
            "duration":duration,"processing_time":data.get("processing_time"),
        },
        "input_words":input_meta,
        "word_timing_repairs":repair_meta,
        "gap_diagnostics":gap_stats(words),
        "segmentation":{
            "initial_cues":len(initial),
            "tiny_cues_merged":tiny,
            "fast_neighbor_cues_merged":fast,
            "final_cues":len(cues),
        },
        "display_timing":display,
        "validation":val,
    }
    if args.report:
        args.report.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")

    print(f"Profile:                    {args.profile}")
    print(f"Top-level words:            {len(words)}")
    print(f"Zero/near-zero attempted:   {repair_meta['zero_or_near_zero_attempted']}")
    print(f"Zero/near-zero effective:   {repair_meta['zero_or_near_zero_effectively_repaired']}")
    print(f"Zero/near-zero remaining:   {repair_meta['zero_or_near_zero_after']}")
    print(f"Initial cues:               {len(initial)}")
    print(f"Tiny cues merged:           {tiny}")
    print(f"Fast neighbors merged:      {fast}")
    print(f"Final cues:                 {len(cues)}")
    print(f"Above target CPS:           {display['cues_above_target_cps']}")
    print(f"Above hard CPS:             {display['cues_above_hard_cps']}")
    print(f"Median CPS:                 {display['median_cps']:.2f}")
    print(f"P90 CPS:                    {display['p90_cps']:.2f}")
    print(f"Maximum CPS:                {val['maximum_cps']:.2f}")
    print(f"Cue overlaps:               {val['cue_overlaps']}")
    print("Validation:                 PASSED")
    print(f"Created:                    {args.output_srt}")
    if args.report: print(f"Report:                     {args.report}")

if __name__=="__main__":
    main()
