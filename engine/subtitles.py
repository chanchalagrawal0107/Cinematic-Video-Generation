"""Phase 5: subtitles on the voice timeline → SRT, VTT, ASS (README §6 Phase 5).

Each scene's subtitle (the verbatim source text) is wrapped at word boundaries into lines of ≤42 characters, two lines
per cue. Cue boundaries inside a scene sit in the pause between the real spoken words (Whisper word times from the QA
pass, words.json); without them the scene's audio time is shared between cues by character count. Right-to-left lines
(Arabic, Hebrew, Urdu) start with RLM (U+200F) so players lay out punctuation right-to-left. Chinese and Japanese wrap at
any character, and Chinese / Japanese / Korean lines hold 40% of the characters (full-width glyphs). The ASS file is what
Phase 6 burns in (font per language from config.yaml `languages`, files in assets/fonts).
"""
import json
import math
import re
import textwrap
from pathlib import Path

from engine import voice
from engine.analyze import CFG, LANGS, ROOT, UNSPACED

RLM = "\u200f"
LINE_CHARS = {"16:9": 42, "9:16": 28, "1:1": 32}  # narrow frames get shorter lines
PLAY_RES = {"16:9": (1280, 720), "9:16": (720, 1280), "1:1": (720, 720)}
WIDE = ("zh", "ja", "ko")  # full-width glyphs: ~16 per line at 16:9 (Netflix: zh/ko 16, ja 13)
NO_START = "，。、；：！？）」』”’》"  # Chinese/Japanese punctuation that may not start a line
SENTENCE_END = re.compile(r"(?<=[.!?؟۔।॥])\s+|(?<=[。！？])")  # Latin "." only before a space: "3.5" stays whole


def wrap(text, width, unspaced=False):
    """Balanced lines: '50 chars' becomes 25+25, not 42+8. unspaced (Chinese, Japanese): break after punctuation when the
    lines still fit, else balanced at any character; never start a line with closing punctuation (kinsoku)."""
    n = math.ceil(len(text) / width)
    w = min(width, math.ceil(len(text) / n) + (0 if unspaced else 6))
    if not unspaced:
        return textwrap.wrap(text, w, break_long_words=False)
    spaced = re.sub(f"([{NO_START}])", r"\1 ", text)  # a space after punctuation = a break point for textwrap
    lines = [re.sub(f"([{NO_START}]) ", r"\1", ln) for ln in textwrap.wrap(spaced, width, break_long_words=False)]
    if len(lines) > n or max(map(len, lines)) > width:  # no punctuation break fits: balanced lines, broken anywhere
        lines = [re.sub(f"([{NO_START}]) ", r"\1", ln) for ln in textwrap.wrap(spaced, w, break_long_words=True)]
    for i in range(1, len(lines)):
        while lines[i] and lines[i][0] in NO_START:
            lines[i - 1], lines[i] = lines[i - 1] + lines[i][0], lines[i][1:]
    return [ln for ln in lines if ln]


def rlm(lang):
    return RLM if LANGS[lang].get("rtl") else ""


def _letters(text):
    return sum(map(len, voice._norm(text)))  # letters only: punctuation and tashkeel differ between source and Whisper


def boundaries(chunks, t0, t1, words):
    """End time of every cue but the last: the pause between spoken words at the same share of the letters as the
    chunk boundary in the source text. None when the words don't fit (too few, or the times would not increase)."""
    ws = [w for w in words if t0 - 0.1 <= (w[1] + w[2]) / 2 <= t1 + 0.1]
    if len(ws) < len(chunks):
        return None
    pos, n = [], 0
    for w in ws:
        n += _letters(w[0])
        pos.append(n)
    sizes = [_letters(" ".join(c)) for c in chunks]
    out, done = [], 0
    for k in sizes[:-1]:
        done += k
        target = done / sum(sizes) * pos[-1]
        i = min(range(len(ws) - 1), key=lambda j: abs(pos[j] - target))
        out.append((ws[i][2] + ws[i + 1][1]) / 2)
    edges = [t0, *out, t1]
    return out if all(b - a >= 0.3 for a, b in zip(edges, edges[1:])) else None


def cues(sb, words=()):
    """[(start_s, end_s, [line, line])] on the final timeline. words: Whisper [(word, start, end)] on that timeline."""
    out = []
    for t, s in zip(voice.starts(sb), sb.scenes):
        if not (s.subtitle and s.audio_path):
            continue
        w, cut = round(LINE_CHARS[sb.aspect_ratio] * (0.4 if sb.language in WIDE else 1)), sb.language in UNSPACED
        # A cue never spans a sentence end; within a sentence, balanced cues of ≤2 lines (no one-word orphan cue).
        chunks = [wrap(piece, w, cut) for sent in SENTENCE_END.split(s.subtitle) if sent for piece in wrap(sent, 2 * w, cut)]
        t0, span = t + voice.LEAD_S, voice.wav_seconds(ROOT / s.audio_path)
        ends = len(chunks) > 1 and boundaries(chunks, t0, t0 + span, words)
        if not ends:  # share the time by character count
            total, ends, acc = sum(len(" ".join(c)) for c in chunks), [], t0
            for c in chunks[:-1]:
                acc += span * len(" ".join(c)) / total
                ends.append(acc)
        for a, b, c in zip([t0, *ends], [*ends, t0 + span], chunks):
            out.append((a, b, [rlm(sb.language) + ln for ln in c]))
    return out


def _ts(t, sep=","):
    ms = round(t * 1000)
    return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02}{sep}{ms % 1000:03}"


def srt(cs):
    return "\n".join(f"{i}\n{_ts(a)} --> {_ts(b)}\n" + "\n".join(ls) + "\n" for i, (a, b, ls) in enumerate(cs, 1))


def vtt(cs):
    return "WEBVTT\n\n" + "\n".join(f"{_ts(a, '.')} --> {_ts(b, '.')}\n" + "\n".join(ls) + "\n" for a, b, ls in cs)


def ass(cs, sb, labels=(), card=None):
    """labels: [(start_s, end_s, text)] drawn as a small top-right corner tag (Phase 6: AI / stock source labels).
    card: (start_s, end_s, text) shown top-centre with a fade (Phase 8: "historically inspired" disclaimer)."""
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
Style: Default,{LANGS[sb.language]['font']},{c['size']},{c['color']},&H000000FF,{c['box']},{c['box']},0,0,0,0,100,100,0,0,3,8,0,{c['alignment']},40,40,{c['margin_v']},1
Style: Card,{LANGS[sb.language]['font']},{c['card_size']},&H00FFFFFF,&H000000FF,&H90000000,&H90000000,0,0,0,0,100,100,0,0,3,14,0,8,60,60,70,1
Style: Label,Noto Sans,{c['label_size']},&H30FFFFFF,&H000000FF,&HA0000000,&HA0000000,0,0,0,0,100,100,0,0,3,4,0,9,16,16,14,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    nl = r"\N"  # ASS hard line break
    clean = lambda t: t.translate({ord("{"): "(", ord("}"): ")", ord("\\"): "/"})  # noqa: E731  ASS override characters
    return (head + "".join(f"Dialogue: 0,{cs_ts(a)},{cs_ts(b)},Default,,0,0,0,,{nl.join(ls)}\n" for a, b, ls in cs)
            + "".join(f"Dialogue: 1,{cs_ts(a)},{cs_ts(b)},Label,,0,0,0,,{clean(t)}\n" for a, b, t in labels)
            + "".join(f"Dialogue: 2,{cs_ts(a)},{cs_ts(b)},Card,,0,0,0,,{{\\fad(500,700)}}{rlm(sb.language)}{clean(t)}\n"
                      for a, b, t in ([card] if card else [])))


def load_words(job_dir):
    """Whisper word times from the QA pass, if they belong to the current narration.wav."""
    w, n = Path(job_dir) / "words.json", Path(job_dir) / "narration.wav"
    return json.loads(w.read_text(encoding="utf-8")) if w.exists() and w.stat().st_mtime >= n.stat().st_mtime else []


def write_all(sb, job_dir):
    cs = cues(sb, load_words(job_dir))
    out = []
    for ext, text in (("srt", srt(cs)), ("vtt", vtt(cs)), ("ass", ass(cs, sb))):
        p = Path(job_dir) / f"subs.{ext}"
        p.write_text(text, encoding="utf-8-sig" if ext == "srt" else "utf-8")  # BOM: some Windows players need it for SRT
        out.append(p)
    return out


if __name__ == "__main__":  # self-check
    assert _ts(3661.5) == "01:01:01,500" and wrap("a" * 20 + " " + "b" * 29, 42) == ["a" * 20, "b" * 29]
    assert wrap("傍晚时分，老船夫把一盏红灯笼挂在船头。", 16, True) == ["傍晚时分，", "老船夫把一盏红灯笼挂在船头。"]  # at "，"
    assert wrap("黎明时分，老渔夫把他的小船推进了平静的大海。", 16, True) == ["黎明时分，老渔夫把他", "的小船推进了平静的大海。"]
    assert wrap("一二三四五六七八九十。一二三四五六七八九", 10, True)[0].endswith("。")  # "。" never starts a line
    # 2 chunks of equal length; the speaker pauses 2.0-3.0 s after word 2 → the cue switches in that pause, not at 2.5
    ws = [("aaaa", 0.0, 0.5), ("bbbb", 0.5, 2.0), ("cccc", 3.0, 3.5), ("dddd", 3.5, 4.0)]
    assert boundaries([["aaaa bbbb"], ["cccc dddd"]], 0.0, 4.0, ws) == [2.5]
    ws = [("aa", 0.0, 0.5), ("bbbbbb", 0.6, 3.0), ("cc", 3.2, 3.5), ("dd", 3.6, 4.0)]
    assert boundaries([["aa bbbbbb"], ["cc dd"]], 0.0, 4.0, ws) == [3.1]
    assert boundaries([["aa"], ["bb"]], 0.0, 4.0, ws[:1]) is None  # too few words → character-count fallback
    from types import SimpleNamespace
    sb = SimpleNamespace(language="ar", aspect_ratio="16:9")
    cs = [(0.2, 2.0, [RLM + "مع بزوغ الفجر،"])]
    assert "Card" not in ass(cs, sb).split("[Events]")[1]  # no card: no card event (and no crash)
    assert ass(cs, sb, [(0, 5, "Stock · X")], (0, 4.5, "تنبيه")).count("Dialogue:") == 3
    print(srt([(0.2, 2.0, [RLM + "مع بزوغ الفجر،"])]))
