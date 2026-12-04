"""Phase 9 cost evidence: per-job compute seconds by stage, from outputs/<job>/timings.json and storyboard.json.
Prints the markdown table used in docs/COST_INFRA.md §1. Run: python bench/phase9_cost.py [job ...]"""
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "outputs"
LLM = ("analysis", "storyboard")
STOCK = ("route_retrieve", "qa")
AUDIO = ("voice", "voice_qa")
# per-item render keys; "render" is their sum for one run and "regenerate_*" repeats an item, so neither is added
ITEMS = ("reference_", "keyframe_", "i2v_", "t2v_", "t2i_")


def row(job):
    t = json.loads((OUT / job / "timings.json").read_text())
    sb = json.loads((OUT / job / "storyboard.json").read_text(encoding="utf-8"))
    items = {k: v for k, v in t.items() if k.startswith(ITEMS)}
    gen = sum(items.values())
    llm, stock, audio, comp = (sum(t.get(k, 0) for k in ks) for ks in (LLM, STOCK, AUDIO, ("compose_16x9",)))
    total = llm + stock + gen + audio + comp
    dur = sum(s["duration_s"] for s in sb["scenes"])
    kinds = {}
    for s in sb["scenes"]:
        kinds[s.get("source_type") or "none"] = kinds.get(s.get("source_type") or "none", 0) + 1
    regen = sum(k.startswith("regenerate_") for k in t)
    return dict(job=job, lang=sb["language"], scenes=len(sb["scenes"]), dur=dur, llm=llm, stock=stock, gen=gen,
                audio=audio, comp=comp, total=total, per_s=total / dur if dur else 0, regen=regen,
                mix=" · ".join(f"{v} {k}" for k, v in sorted(kinds.items())))


def main(jobs):
    rows = [row(j) for j in jobs if (OUT / j / "timings.json").exists() and (OUT / j / "storyboard.json").exists()]
    print("| Job | Lang | Scenes | Video s | LLM s | Stock+QA s | AI render s | Voice+QA s | Compose s | **Total min** | s per video-s | Visual mix |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['job']} | {r['lang']} | {r['scenes']} | {r['dur']:.1f} | {r['llm']:.0f} | {r['stock']:.0f} | {r['gen']:.0f} | "
              f"{r['audio']:.0f} | {r['comp']:.0f} | **{r['total'] / 60:.1f}** | {r['per_s']:.0f} | {r['mix']} |")
    n = sum(len(json.loads((OUT / r['job'] / 'storyboard.json').read_text(encoding='utf-8'))['scenes']) for r in rows)
    print(f"\nscene regenerations: {sum(r['regen'] for r in rows)} over {n} scenes")
    return rows


# Unit costs on the RTX 3050 6 GB, seconds, read off the table above and docs/MODEL_COMPARISON.md §5 [M]
UNIT = dict(llm=30, stock=40, still=40, t2v=625, i2v=300, reference=150, voice=3)
SCENE_S = 6.0      # engine/analyze.py SCENE_TARGET_S
MISS = 0.5         # share of scenes the keyless stock libraries can't fill (Samples 01-03, 08) [M]
CHAR_SHARE = 0.3   # share of scenes with a recurring character in narrative text (Samples 01, 04, 06) [P]


def project(video_s, mode, max_t2v=2, max_i2v=8):
    """Laptop compute seconds for one video (README Phase 9 formula, before retries)."""
    n = max(1, round(video_s / SCENE_S))
    base = n * (UNIT["llm"] + UNIT["voice"]) + 5 + 0.25 * video_s  # analysis/storyboard + voice + compose
    if mode == "all_ai":
        return base + n * UNIT["t2v"]
    if mode == "i2v_only":
        return base + UNIT["reference"] + n * UNIT["i2v"]
    if mode in ("stock_only", "fast_demo"):
        return base + n * UNIT["stock"] + round(n * MISS) * UNIT["still"]
    chars = min(max_i2v, round(n * CHAR_SHARE))  # hybrid: character scenes skip stock (router rule 1)
    misses = round((n - chars) * MISS)
    t2v = min(max_t2v, misses)
    return (base + (n - chars) * UNIT["stock"] + UNIT["reference"] * (chars > 0) + chars * UNIT["i2v"]
            + t2v * UNIT["t2v"] + (misses - t2v) * UNIT["still"])


if __name__ == "__main__":
    main(sys.argv[1:] or sorted(p.parent.name for p in OUT.glob("*/timings.json")))
    print("\nprojected laptop minutes per video [P from M]")
    for mode in ("stock_only", "hybrid", "i2v_only", "all_ai"):
        print(mode, {d: round(project(d, mode) / 60, 1) for d in (30, 60, 180, 300, 600)})
    # self-check against the measured runs: hybrid 30-38 s took 17-32 min (the model spends the full T2V budget, so it
    # sits at the top of that range); fast_demo 27-36 s took 8-11 min
    assert 25 <= project(36, "hybrid") / 60 <= 42 and 5 <= project(30, "stock_only") / 60 <= 12
