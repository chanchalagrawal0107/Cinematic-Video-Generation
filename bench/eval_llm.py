"""Phase 2 evaluation: does the analysis/storyboard capture what the PDF expects, per sample? (real Arabic text, not benchmarks)

Each expected element is checked in the analysis field it belongs to, against a small synonym list.
Usage: python bench/eval_llm.py [model ...]   → samples/storyboards[/<model>]/*.json + bench/llm_eval.json
"""
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from engine.analyze import storyboard  # noqa: E402

# (label, fields to search, any-of synonyms). Fields: dotted names on the Storyboard JSON; "*" = whole analysis.
EXPECTED = {
    "01_fisherman_ar": {"target": 40, "elements": [
        ("time: early morning", ["analysis.time_of_day"], ["dawn", "sunrise", "early morning", "daybreak"]),
        ("character: fisherman", ["analysis.characters"], ["fisherman"]),
        ("location: coastal village / house by the sea", ["analysis.locations", "analysis.environment"], ["village", "coast", "seaside", "by the sea", "overlooking the sea", "house"]),
        ("environment: seaside", ["analysis.environment", "analysis.locations"], ["sea", "coast", "shore", "beach"]),
        ("objects: fishing nets", ["analysis.objects"], ["net"]),
        ("objects: wooden boat", ["analysis.objects"], ["wooden boat", "wooden fishing boat"]),
        ("lighting: golden sunrise", ["analysis.lighting"], ["golden"]),
        ("actions: leaves house → boat → sails", ["analysis.actions"], ["leav", "left", "exit", "steps out", "walk", "depart", "goes out", "head"]),
        ("style: cinematic realism", ["analysis.visual_style"], ["cinematic", "realis"]),
        ("mood: calm & peaceful", ["analysis.mood"], ["calm", "peace", "seren", "tranquil"]),
        ("birds over the sea", ["analysis.objects", "analysis.actions", "scenes"], ["bird"]),
    ]},
    "02_souk_ar": {"target": 40, "elements": [
        ("content type historical", ["analysis.content_type"], ["historical"]),
        ("ancient Arab city", ["analysis.locations", "analysis.period", "analysis.environment"], ["ancient", "old", "historic", "medieval"]),
        ("market / souk", ["analysis.locations", "analysis.environment"], ["market", "souk", "bazaar"]),
        ("traders & craftsmen", ["analysis.characters", "analysis.summary", "analysis.actions", "scenes"], ["trader", "merchant", "craftsm", "artisan"]),
        ("colourful fabrics", ["analysis.objects"], ["fabric", "textile", "cloth"]),
        ("aromatic spices", ["analysis.objects"], ["spice"]),
        ("narrow alleys", ["analysis.locations", "analysis.environment", "scenes"], ["alley", "lane", "narrow"]),
        ("travellers resting", ["analysis.characters", "analysis.actions", "scenes"], ["travel"]),
        ("stone buildings", ["analysis.objects", "analysis.locations", "scenes"], ["stone"]),
        ("speculation flagged", ["analysis.speculative_notes"], [r"\w{4,}"]),
    ]},
    "03_water_cycle_ar": {"target": 45, "order": ["evaporat|vapou?r", "condens|droplet", "rain", "river|return"], "elements": [
        ("content type educational", ["analysis.content_type"], ["educational"]),
        ("sun heats seas", ["analysis.key_concepts", "analysis.actions"], ["sun", "heat"]),
        ("evaporation", ["analysis.key_concepts"], ["evaporat"]),
        ("vapour rises", ["analysis.key_concepts", "analysis.actions", "scenes"], ["vapo", "rise"]),
        ("condensation", ["analysis.key_concepts"], ["condens"]),
        ("cloud formation", ["analysis.key_concepts"], ["cloud"]),
        ("rainfall", ["analysis.key_concepts"], ["rain", "precipitat"]),
        ("returns to rivers and seas", ["analysis.key_concepts", "analysis.actions"], ["river", "return", "runoff", "collect"]),
    ]},
    "04_explorer_en": {"target": 30, "elements": [
        ("register English", ["analysis.language_register"], ["english"]),
        ("character: young explorer", ["analysis.characters"], ["explorer"]),
        ("time: sunrise", ["analysis.time_of_day"], ["sunrise", "dawn", "morning"]),
        ("dense forest, towering trees", ["analysis.environment", "analysis.locations"], ["forest"]),
        ("morning mist", ["*"], ["mist"]),
        ("sunlight through branches", ["analysis.lighting"], ["sun", "filter", "branch"]),
        ("hidden waterfall", ["analysis.objects", "analysis.locations"], ["waterfall"]),
        ("crystal-clear lake", ["analysis.objects", "analysis.locations"], ["lake"]),
    ]},
    "05_honeybees_ar": {"target": None, "order": ["nectar", "dance", "wax|honeycomb|hexagon", "queen"], "elements": [
        ("content type educational", ["analysis.content_type"], ["educational"]),
        ("worker bee", ["analysis.characters", "analysis.key_concepts", "analysis.main_subject"], ["bee"]),
        ("nectar collection", ["analysis.key_concepts", "analysis.actions"], ["nectar"]),
        ("pollination", ["analysis.key_concepts"], ["pollinat", "pollen"]),
        ("waggle / round dance", ["analysis.key_concepts", "analysis.actions"], ["dance"]),
        ("hexagonal wax cells", ["analysis.key_concepts", "analysis.objects"], ["hexagon", "wax", "comb"]),
        ("evaporating water → honey", ["analysis.key_concepts", "analysis.actions"], ["evaporat", "fan", "wing"]),
        ("the queen lays eggs", ["analysis.key_concepts", "analysis.characters"], ["queen"]),
        ("cooperation & protecting bees", ["analysis.key_concepts", "analysis.summary"], ["cooperat", "protect", "teamwork", "organi"]),
    ]},
    "06_character_en": {"target": 20, "elements": [
        ("character: Salem", ["analysis.characters"], ["salem"]),
        ("bible: curly black hair", ["analysis.characters"], ["curly"]),
        ("bible: white thobe", ["analysis.characters"], ["thobe", "thawb"]),
        ("bible: checkered scarf", ["analysis.characters"], ["checker", "chequer", "keffiyeh", "shemagh", "scarf"]),
        ("traditional mud-brick house", ["analysis.locations", "analysis.objects", "scenes"], ["mud", "brick", "traditional house"]),
        ("village lane with palms", ["*"], ["palm"]),
        ("garden with trees and flowers", ["analysis.locations", "scenes"], ["garden"]),
    ]},
}


def field_text(sb, name):
    if name == "*":
        return json.dumps(sb["analysis"], ensure_ascii=False)
    if name == "scenes":
        return " ".join(s["description"] + " " + s["prompt"] for s in sb["scenes"])
    obj = sb
    for part in name.split("."):
        obj = obj[part]
    return json.dumps(obj, ensure_ascii=False) if not isinstance(obj, str) else obj


def score(sample, sb):
    spec = EXPECTED[sample]
    hits = []
    for label, fields, syns in spec["elements"]:
        text = " ".join(field_text(sb, f) for f in fields).lower()
        hits.append((label, any(re.search(s, text) for s in syns)))
    checks = {}
    if "order" in spec:  # first scene mentioning each concept must not go backwards
        firsts = []
        for pat in spec["order"]:
            idx = [i for i, s in enumerate(sb["scenes"]) if re.search(pat, (s["description"] + s["prompt"]).lower())]
            firsts.append(idx[0] if idx else None)
        checks["concept_order"] = None not in firsts and firsts == sorted(firsts)
        checks["concept_first_scene"] = dict(zip(spec["order"], firsts))
    bibles = {c["id"]: c["bible"] for c in sb["characters"]}
    checks["bible_in_every_character_prompt"] = all(bibles[c] in s["prompt"] for s in sb["scenes"] for c in s["characters"] if c in bibles)
    checks["distinct_camera_angles"] = len({s["camera_angle"] for s in sb["scenes"]})
    checks["narration_verbatim"] = " ".join(s["narration"] for s in sb["scenes"] if s["narration"]).split() == \
        sb["source_text"].replace("ـ", "").split()
    return {"recall": round(sum(h for _, h in hits) / len(hits), 3), "missed": [l for l, h in hits if not h],
            "scenes": len(sb["scenes"]), "est_duration_s": sb["estimated_duration_s"], "timings_s": sb["timings_s"], **checks}


def run(model, out_dir):
    results = {}
    only = [x for x in os.getenv("SAMPLES", "").split(",") if x]  # e.g. SAMPLES=02_souk_ar to re-run one sample
    for sample, spec in EXPECTED.items():
        if only and sample not in only:
            continue
        text = (ROOT / "samples" / "inputs" / f"{sample}.txt").read_text(encoding="utf-8")
        t0 = time.time()
        try:
            sb = json.loads(storyboard(text, sample, model=model, target_s=spec["target"]).model_dump_json())
        except Exception as e:  # a failed sample is a result
            results[sample] = {"error": f"{type(e).__name__}: {e}"[:500], "seconds": round(time.time() - t0, 1)}
            print(sample, "ERROR", results[sample]["error"][:200], flush=True)
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{sample}.json").write_text(json.dumps(sb, ensure_ascii=False, indent=2), encoding="utf-8")
        results[sample] = score(sample, sb)
        print(sample, json.dumps(results[sample], ensure_ascii=False), flush=True)
    return results


def out_dir(m, i):
    return ROOT / "samples" / "storyboards" if i == 0 and m == "qwen3:8b" else ROOT / "bench" / "storyboards" / re.sub(r"\W+", "_", m)


def rescore(path):
    """Re-score saved storyboards (no LLM) after changing EXPECTED; keeps timings from the saved files."""
    allres = json.loads(path.read_text(encoding="utf-8"))
    for i, m in enumerate(allres):
        for sample in EXPECTED:
            f = out_dir(m, i) / f"{sample}.json"
            if f.exists():
                allres[m][sample] = score(sample, json.loads(f.read_text(encoding="utf-8")))
    path.write_text(json.dumps(allres, ensure_ascii=False, indent=2), encoding="utf-8")
    return allres


if __name__ == "__main__" and sys.argv[1:2] == ["--rescore"]:
    for m, r in rescore(ROOT / "bench" / "llm_eval.json").items():
        print(m, {k: v.get("recall", v.get("error", "")[:60]) for k, v in r.items()})
elif __name__ == "__main__":
    models = sys.argv[1:] or ["qwen3:8b"]
    path = ROOT / "bench" / "llm_eval.json"
    allres = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for i, m in enumerate(models):
        allres[m] = {**allres.get(m, {}), **run(m, out_dir(m, i))}
        path.write_text(json.dumps(allres, ensure_ascii=False, indent=2), encoding="utf-8")
