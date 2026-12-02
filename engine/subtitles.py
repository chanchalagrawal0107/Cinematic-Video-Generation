"""Phase 5: subtitles on the voice timeline → SRT, VTT, ASS (README §6 Phase 5).

Each scene's subtitle (the verbatim source text) is wrapped at word boundaries into lines of ≤42 characters, two lines
per cue, and the scene's real audio time is shared between its cues by character count. Arabic lines start with RLM
(U+200F) so players lay out punctuation right-to-left. The ASS file is what Phase 6 burns in (font from assets/fonts).
"""
import math
import textwrap
from pathlib import Path

from engine import voice
from engine.voice import CFG, ROOT

RLM = "\u200f"
LINE_CHARS = {"16:9": 42, "9:16": 28, "1:1": 32}  # narrow frames get shorter lines
PLAY_RES = {"16:9": (1280, 720), "9:16": (720, 1280), "1:1": (720, 720)}


def wrap(text, width):
    """Balanced lines: '50 chars' becomes 25+25, not 42+8."""
    n = math.ceil(len(text) / width)
    return textwrap.wrap(text, min(width, math.ceil(len(text) / n) + 6), break_long_words=False)


def cues(sb):
    """[(start_s, end_s, [line, line])] on the final timeline."""
    out = []
    for t, s in zip(voice.starts(sb), sb.scenes):
        if not (s.subtitle and s.audio_path):
            continue
        lines = wrap(s.subtitle, LINE_CHARS[sb.aspect_ratio])
        chunks = [lines[i:i + 2] for i in range(0, len(lines), 2)]
        total = sum(len(" ".join(c)) for c in chunks)
        t0, span = t + voice.LEAD_S, voice.wav_seconds(ROOT / s.audio_path)
        for c in chunks:
            d = span * len(" ".join(c)) / total
            out.append((t0, t0 + d, [RLM + ln if sb.language == "ar" else ln for ln in c]))
            t0 += d
    return out


def _ts(t, sep=","):
    ms = round(t * 1000)
    return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02}{sep}{ms % 1000:03}"


def srt(cs):
    return "\n".join(f"{i}\n{_ts(a)} --> {_ts(b)}\n" + "\n".join(ls) + "\n" for i, (a, b, ls) in enumerate(cs, 1))


def vtt(cs):
    return "WEBVTT\n\n" + "\n".join(f"{_ts(a, '.')} --> {_ts(b, '.')}\n" + "\n".join(ls) + "\n" for a, b, ls in cs)


def ass(cs, sb):
    c = CFG["subtitles"]
    w, h = PLAY_RES[sb.aspect_ratio]
    cs_ts = lambda t: f"{int(t // 3600)}:{int(t // 60 % 60):02}:{t % 60:05.2f}"  # noqa: E731  (H:MM:SS.cc)
    # BorderStyle 3 = opaque box drawn in OutlineColour (alpha 0x80 = semi-transparent); Outline = box padding.
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {w}
PlayResY: {h}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{c['font'][sb.language]},{c['size']},{c['color']},&H000000FF,{c['box']},{c['box']},0,0,0,0,100,100,0,0,3,8,0,{c['alignment']},40,40,{c['margin_v']},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    nl = r"\N"  # ASS hard line break
    return head + "".join(f"Dialogue: 0,{cs_ts(a)},{cs_ts(b)},Default,,0,0,0,,{nl.join(ls)}\n" for a, b, ls in cs)


def write_all(sb, job_dir):
    cs = cues(sb)
    out = []
    for ext, text in (("srt", srt(cs)), ("vtt", vtt(cs)), ("ass", ass(cs, sb))):
        p = Path(job_dir) / f"subs.{ext}"
        p.write_text(text, encoding="utf-8-sig" if ext == "srt" else "utf-8")  # BOM: some Windows players need it for SRT
        out.append(p)
    return out


if __name__ == "__main__":  # self-check
    assert _ts(3661.5) == "01:01:01,500" and wrap("a" * 20 + " " + "b" * 29, 42) == ["a" * 20, "b" * 29]
    print(srt([(0.2, 2.0, [RLM + "مع بزوغ الفجر،"])]))
