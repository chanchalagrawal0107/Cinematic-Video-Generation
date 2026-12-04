"""Phase 2: text → semantic analysis → storyboard (README §6 Phase 2).

Semantic-fidelity rule: the LLM never rewrites the narration. Code splits the source into numbered clauses; the LLM
groups clause ids into scenes and adds the visual interpretation; code verifies every clause is used exactly once,
in order. Narration and subtitles are therefore always the original text, verbatim.

CLI: python -m engine.analyze samples/inputs/01_fisherman_ar.txt [--model qwen3:8b] [--out samples/storyboards]
"""
import argparse
import json
import math
import os
import re
import time
import zlib
from pathlib import Path

import requests
import yaml
from pydantic import ValidationError

from engine.schema import Analysis, CharacterRef, Scene, Storyboard, StoryboardPlan

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
LANGS = CFG["languages"]  # narration speed `wps` per language; Phase 5 replaces estimates with real TTS durations
UNSPACED = ("zh", "ja")  # written without spaces between words
CJK = "\u3040-\u30ff\u3400-\u9fff"  # kana + Han
OLLAMA = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
LLM = os.getenv("LLM_MODEL", "qwen3:8b")
MIN_SCENE_S, SCENE_PAD_S = 5.0, 0.6
CHUNK_WORDS = 120  # long texts are storyboarded in chunks of about this many words
SCENE_TARGET_S = 6.0  # aim for one narrated scene per ~6 s of screen time
NUM_CTX = 6144  # longest call ≈ 4.5k tokens; 8192 pushed qwen3:8b to 6.6 GB (37% on CPU) and caused CUDA OOM on reload

ANALYSIS_SYSTEM = """You are a film pre-production analyst, fluent in Modern Standard Arabic, the major Arabic dialects, English and
the other major world languages.
Read the source text and extract what a film crew needs to visualise it faithfully.
Rules:
- Write every value in English, except `name_original`, which copies the source wording.
- Keep personal and place names (transliterate them into Latin letters, do not translate them).
- Do not invent facts. If something is neither stated nor clearly implied, write "unspecified".
- You may infer filmable details the text leaves open (clothing, architecture, weather) only when they are culturally and
  historically appropriate. For historical content, list every such inference in `speculative_notes`.
- `characters`: only recurring people or animals central to the text (max 3; none for purely scientific texts).
  Each `bible` is a concrete, reusable visual description (age, build, skin tone, hair, face, clothing, accessories).
- `summary`, `actions` and `objects` contain only what the text says or clearly implies. Never add events (e.g. do not say
  a farmer harvests wheat if the text only says he walks to the field).
- Keep the text's descriptive adjectives on objects and places ("clay oven", "narrow stairway", "silver moonlight").
- `language_register`: for Arabic, "MSA" for formal standard Arabic (including literary prose) or a dialect name only for
  dialect text; for any other language, its English name (e.g. "English", "Urdu").
- `content_type`: "historical" whenever the text depicts a past era, ancient city or old civilisation, even when told as a story;
  "educational" for explanations of processes or facts (science, geography, textbooks); "narrative" for other stories.
- `characters`: `id` is the character's name if they have one, lowercase in Latin letters (e.g. "yusuf", "layla"), otherwise a
  short lowercase role word (e.g. "baker", "shepherd"); never codes like "A1". `name_original` copies the name or role exactly as
  written in the source text, in the source language and script (e.g. "老船夫" for a Chinese text).
  Each `bible` fits the culture and period of the setting (e.g. 1920s dress for a 1920s Cairo street) unless the text says otherwise.
  The image model sees only the bible, never `cultural_notes`: so every bible names the person's ethnicity or region and the
  regional clothing explicitly (e.g. "elderly Chinese man ... traditional dark blue cotton jacket, conical bamboo hat").
  When the text names no place or people, the setting and people belong to the culture of the source language (given
  above the text): an Arabic text gets Arab people and dress, a Japanese text Japanese ones.
  A bible holds only PERMANENT appearance (body, face, hair, clothing, accessories), never props being carried, actions or poses.
- `actions` and `key_concepts` follow the order of the text."""

STORYBOARD_SYSTEM = """You are a film director and storyboard artist. Turn the numbered source clauses into a coherent sequence of cinematic shots.
Rules:
1. COVERAGE: every clause id appears in exactly one scene, and the ids run in ascending order across the scenes (all ids of
   scene k come before all ids of scene k+1). Empty clause_ids are allowed only for an optional silent opening establishing
   shot (first scene) or an optional silent closing shot (last scene), never in between.
2. Make exactly {n_scenes} narrated scenes (plus the optional silent opening/closing shots). Prefer one clause per scene;
   merge neighbouring clauses only when needed to reach that count.
3. FIDELITY: each scene shows literally what its clauses say: the same subject, action, objects, place, time of day and
   lighting. Never show unrelated or generic footage. Every person, animal and object named in the scene's clauses (e.g. goats,
   a brass lantern, a clay oven) must appear in its `prompt`, with the text's adjectives.
4. CONTINUITY: same characters, same location and a natural time progression across scenes, like one film.
5. `prompt`: 40-70 words of natural, concrete visual prose (never labels like "The subject is..."). Open with the shot type and camera
   movement, then the subject doing the action, the setting, the light, the atmosphere and the style ({style}). Example of the FORM only:
   "Slow dolly-in on a baker in a narrow stone bakery kneading dough on a flour-dusted wooden table, warm light from a wood-fired oven,
   steam rising, early morning, intimate and calm, cinematic realism."
   Keep time of day and lighting consistent with the analysis; if the text gives none, use neutral daylight and do not invent one.
   Refer to characters by name or role (e.g. "Yusuf", "the baker"); their appearance is appended automatically.
   Only visible things: no transition words (cut, fade, dissolve), no on-screen text. Silent opening/closing shots need a full prompt too.
6. Vary shots like an editor: wide establishing → medium → close-up details → wide/aerial finale. Use a moving camera
   (dolly, tracking, pan, crane, orbit) in most scenes; "static" at most once. Transitions: "dissolve"/"fade" for time or place changes, "cut" within continuous action.
7. Content type is {content_type}. Educational: show each step of the process clearly and literally, documentary style.
   Historical: "historically inspired" period-accurate architecture and clothing; put modern objects in the negative prompt.
8. `negative_prompt`: artefacts to avoid plus anything that would contradict the text (e.g. plastic objects or cars in a medieval scene).
9. `search_queries`: 2-3 English stock-footage queries, 3-6 words each, combining subject + action + setting."""


URDU = "ٹڈڑںےۓھ"  # Urdu letters Arabic doesn't use
STOPWORDS = {  # frequent function words unique to each Latin-script language
    "en": set("the and of to is was he she it his her with that for on they".split()),
    "es": set("el la los las del y una con por se al es lo pero como más".split()),
    "pt": set("o os as do da dos das e em um uma com não ao na no seu sua".split()),
    "nl": set("het een van op zijn met dat die voor niet hij ook naar werd".split()),
}


def detect_language(text):
    """By script (Hangul, kana, Han, Hebrew, Arabic vs Urdu letters, Devanagari); Latin text by a stopword vote."""
    # ponytail: the stopword vote needs a sentence or two; the API / UI / CLI take an explicit language for short texts.
    letters = len(re.findall(r"[^\W\d_]", text)) or 1
    share = lambda r: len(re.findall(r, text)) / letters  # noqa: E731
    if share(r"[\uac00-\ud7af]") > 0.3:
        return "ko"
    if share(r"[\u3040-\u30ff]") > 0.05:  # any real share of kana is Japanese; Chinese has none
        return "ja"
    if share(r"[\u3400-\u9fff]") > 0.3:
        return "zh"
    if share(r"[\u0590-\u05ff]") > 0.3:
        return "he"
    if share(r"[\u0600-\u06ff]") > 0.3:
        return "ur" if re.search(f"[{URDU}]", text) else "ar"
    if share(r"[\u0900-\u097f]") > 0.3:  # Devanagari (vowel signs aren't letters, so the share runs low: 0.3 still holds)
        return "hi"
    toks = re.findall(r"\w+", text.lower())
    return max(STOPWORDS, key=lambda lang: sum(t in STOPWORDS[lang] for t in toks))  # no votes → "en"


def words(text):
    """Word count; Chinese and Japanese have no spaces, so 2 characters count as one word."""
    cjk = len(re.findall(f"[{CJK}]", text))
    return cjk / 2 + len(re.findall(rf"[^\W{CJK}]+", text)) if cjk else len(text.split())


def join(clauses, lang):
    return ("" if lang in UNSPACED else " ").join(clauses)


def split_clauses(text, min_words=3):
    """Split on sentence and clause punctuation (Arabic, Urdu, Hindi, CJK and Latin); merge pieces shorter than min_words forward."""
    # ponytail: punctuation-based; a comma inside a number ("1,000") splits a clause. Fine for prose input.
    text = re.sub(r"\s+", " ", text.replace("ـ", "")).strip()  # collapse whitespace, drop tatweel
    clauses, buf = [], ""
    for p in re.findall(r"[^.!?؟؛;،,。！？；，、۔।॥]+[.!?؟؛;،,。！？；，、۔।॥]*", text):  # pieces keep their spacing
        buf += p
        if words(buf) >= min_words:
            clauses.append(buf.strip())
            buf = ""
    if buf.strip():
        if clauses:
            clauses[-1] = (clauses[-1] + buf).strip()
        else:
            clauses.append(buf.strip())
    return clauses


def chat(system, user, model_cls, model=LLM, retries=2, check=None):
    """One schema-constrained Ollama call; on invalid output, retry with the error fed back. Returns (obj, seconds)."""
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    t0 = time.time()
    for attempt in range(retries + 1):
        body = {"model": model, "messages": msgs, "stream": False, "think": False, "keep_alive": "10m",
                "format": model_cls.model_json_schema(), "options": {"temperature": 0.3, "num_ctx": NUM_CTX}}
        r = requests.post(f"{OLLAMA}/api/chat", timeout=1800, json=body)
        if r.status_code == 500:  # transient CUDA OOM on reload: Ollama evicts and recovers, so retry once
            time.sleep(5)
            r = requests.post(f"{OLLAMA}/api/chat", timeout=1800, json=body)
        r.raise_for_status()
        content = r.json()["message"]["content"]
        try:
            obj = model_cls.model_validate_json(content)
            if check:
                check(obj)
            return obj, time.time() - t0
        except (ValidationError, ValueError) as e:
            if attempt == retries:
                raise RuntimeError(f"{model_cls.__name__} still invalid after {retries + 1} tries: {e}") from e
            msgs += [{"role": "assistant", "content": content},
                     {"role": "user", "content": f"Your JSON broke a rule: {e}. Return the corrected full JSON."}]


def unload(model=LLM):
    """Free VRAM before the diffusion stage (README rule 3)."""
    requests.post(f"{OLLAMA}/api/generate", json={"model": model, "keep_alive": 0}, timeout=60)


def coverage_check(ids, n_scenes):
    def check(plan):
        used = [i for s in plan.scenes for i in s.clause_ids]
        if used != ids:
            missing = sorted(set(ids) - set(used))
            raise ValueError(f"clause ids across scenes must be exactly {ids} in order; got {used} (missing {missing})")
        if any(not s.clause_ids for s in plan.scenes[1:-1]):
            raise ValueError("empty clause_ids are allowed only in the first or last scene; every scene in between "
                             "must narrate at least one clause")
        narrated = sum(1 for s in plan.scenes if s.clause_ids)
        if narrated < math.ceil(0.75 * n_scenes):  # strict equality cost 3 retries (~8 min) on sample 02
            raise ValueError(f"need about {n_scenes} narrated scenes, got only {narrated}: split merged clauses into separate scenes")
    return check


def english_check(a):
    """Every analysis value except `name_original` must be English (Qwen3 once answered sample 02 entirely in Arabic)."""
    # ponytail: catches non-Latin scripts only; Spanish / Dutch / Portuguese values would pass.
    d = a.model_dump()
    for c in d.pop("characters"):
        c.pop("name_original")
        d[f"character {c['id']}"] = c
    bad = [k for k, v in d.items() if re.search(f"[\u0590-\u097f{CJK}\uac00-\ud7af]", json.dumps(v, ensure_ascii=False))]
    if bad:
        raise ValueError(f"these fields contain non-Latin script but must be written in English: {bad}")


def analyze(text, model=LLM, lang=None):
    name = LANGS.get(lang or detect_language(text), {}).get("name", "unknown")
    return chat(ANALYSIS_SYSTEM, f"Source language: {name}\nSource text:\n{text}", Analysis, model=model, check=english_check)


def storyboard(text, job_id, model=LLM, style="cinematic realism", aspect_ratio="16:9", target_s=None, keep_loaded=False,
               language=None):
    """target_s: desired total length; scenes are lengthened (b-roll + music) when narration alone is shorter.
    language: a `languages` code from config.yaml; default: detected from the text."""
    lang = language or detect_language(text)
    if lang not in LANGS:
        raise ValueError(f"language {lang!r} is not in config.yaml `languages` ({', '.join(LANGS)})")
    clauses = split_clauses(text)
    t0 = time.time()
    analysis, t_analysis = analyze(text, model, lang)
    if lang != "ar":  # code knows the language; don't trust the LLM on this field
        analysis.language_register = LANGS[lang]["name"]

    # Chunk long texts on clause boundaries so each call stays small (faster, fewer coverage errors).
    chunks, cur = [], []
    for i, c in enumerate(clauses):
        cur.append(i)
        if sum(words(clauses[j]) for j in cur) >= CHUNK_WORDS:
            chunks.append(cur)
            cur = []
    if cur:
        chunks.append(cur)

    plans = []
    for chunk in chunks:
        n_words = sum(words(clauses[j]) for j in chunk)
        # Scene count from screen time, not word count: English is read ~2x faster than Arabic (measured Piper rates).
        total_words = sum(map(words, clauses))
        screen_s = max(n_words / LANGS[lang]["wps"], (target_s or 0) * n_words / total_words)
        n_scenes = max(1, min(8, len(chunk), math.ceil(screen_s / SCENE_TARGET_S)))
        system = STORYBOARD_SYSTEM.format(n_scenes=n_scenes, style=style, content_type=analysis.content_type)
        user = json.dumps({
            "clauses": [{"id": j, "text": clauses[j]} for j in chunk],
            "analysis": analysis.model_dump(),
            "previous_scene": plans[-1].description if plans else None,
            "aspect_ratio": aspect_ratio,
        }, ensure_ascii=False)
        plan, _ = chat(system, user, StoryboardPlan, model=model, check=coverage_check(chunk, n_scenes))
        plans.extend(plan.scenes)
    t_story = time.time() - t0 - t_analysis
    if not keep_loaded:
        unload(model)

    bibles = {c.id: f"{c.role}: {c.bible}" for c in analysis.characters}
    # The LLM may refer to a character by id, role or name ("Salem" vs id "salem"); map every reference to its id.
    alias = {k.lower(): c.id for c in analysis.characters for k in (c.id, c.role, c.name_original)}
    silent, narrated = sum(1 for p in plans if not p.clause_ids), sum(1 for p in plans if p.clause_ids)
    min_scene = max(MIN_SCENE_S, ((target_s or 0) - 3.0 * silent) / max(narrated, 1))
    scenes = []
    for n, p in enumerate(plans, 1):
        src = join([clauses[i] for i in p.clause_ids], lang)
        prompt = p.prompt
        p.characters = list(dict.fromkeys(alias.get(c.lower(), c) for c in p.characters))
        for cid in p.characters:  # consistency: the exact bible text must be in the prompt
            if cid in bibles and bibles[cid] not in prompt:
                prompt = f"{prompt.rstrip('. ')}. {bibles[cid]}."
        narr_s = words(src) / LANGS[lang]["wps"] + SCENE_PAD_S if src else 0
        scenes.append(Scene(**{**p.model_dump(), "prompt": prompt}, id=f"S{n:02d}", source_text=src, narration=src,
                            subtitle=src, duration_s=round(max(narr_s, min_scene if src else 3.0), 1)))

    return Storyboard(
        job_id=job_id, language=lang, style=style, aspect_ratio=aspect_ratio, source_text=text, analysis=analysis,
        characters=[CharacterRef(**c.model_dump(), seed=zlib.crc32(c.id.encode()) % 2**31) for c in analysis.characters],
        scenes=scenes, estimated_duration_s=round(sum(s.duration_s for s in scenes), 1), llm=model, target_s=target_s,
        timings_s={"analysis": round(t_analysis, 1), "storyboard": round(t_story, 1)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--model", default=LLM)
    ap.add_argument("--style", default="cinematic realism")
    ap.add_argument("--aspect", default="16:9")
    ap.add_argument("--target", type=float, default=None, help="target total seconds")
    ap.add_argument("--language", choices=list(LANGS), help="default: detected from the text")
    ap.add_argument("--out", default="samples/storyboards")
    a = ap.parse_args()
    for f in a.inputs:
        f = Path(f)
        sb = storyboard(f.read_text(encoding="utf-8"), f.stem, model=a.model, style=a.style, aspect_ratio=a.aspect, target_s=a.target,
                        language=a.language)
        out = Path(a.out) / f"{f.stem}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(sb.model_dump_json(indent=2), encoding="utf-8")
        print(f"{out}: {len(sb.scenes)} scenes, ~{sb.estimated_duration_s}s, {sb.timings_s}")


if __name__ == "__main__":
    main()
