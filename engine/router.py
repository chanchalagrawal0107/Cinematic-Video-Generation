"""Scene router (README Phase 4): rule-based, explainable choice of each scene's visual source.

hybrid (default), first rule that holds:
  1. a recurring character is in the scene → ai_image_i2v      (keyframe from the character reference keeps identity)
     once max_i2v_scenes are used → ai_image_kenburns from the same reference keyframe (identity kept, no motion model)
  2. the best stock candidate passes the SigLIP threshold → stock_video / stock_image   (cheapest, fastest)
  3. text-to-video clips used < max_ai_clips → ai_video         (T2V)
  4. otherwise → ai_image_kenburns                               (one SDXL image + camera move; cheap)
Modes A/B/C/D = all_ai / stock_only / hybrid / i2v_only (config.yaml `mode`). The reason lands in scene.route_reason.
fast_demo (live demo, README Phase 7): hybrid with both budgets at 0: no T2V, and every character scene is a reference
keyframe + Ken Burns (~30 s per scene instead of ~4.5 min of I2V).

CLI: python -m engine.router samples/storyboards/03_water_cycle_ar.json [--mode stock_only]
     → outputs/<job>/storyboard.json (routes, stock assets, QA) + outputs/<job>/retrieval.json (every ranking)
"""
import json
import time
from collections import Counter
from pathlib import Path

import requests
import yaml

from engine import retrieve

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
MODES = ("hybrid", "stock_only", "all_ai", "i2v_only", "fast_demo")
STOCK_FIELDS = ("asset_path", "provider", "license", "author", "source_url", "qa_score", "qa_passed")


GENERIC = ("educational", "documentary")  # subjects stand for a species or a role, not an individual


def recurring(sb):
    """Character ids seen in 2+ scenes: identity must hold across shots, which stock footage can't do.
    Educational / documentary texts have none: their "worker bee" is any bee, so locking one bee's look buys nothing,
    and stock footage of the real thing beats a reference keyframe (Sample 05: four near-identical bee shots)."""
    analysis = getattr(sb, "analysis", None)
    if analysis and analysis.content_type in GENERIC:
        return set()
    n = Counter(c for s in sb.scenes for c in set(s.characters))
    return {c.id for c in sb.characters if n[c.id] >= 2}


def stock_key(s):
    """The retrieval key (provider:kind:id) of a scene's stock pick."""
    prov, _, sid = s.provider.partition(":")
    return f"{prov}:{'video' if s.source_type == 'stock_video' else 'photo'}:{sid}"


def route(sb, mode=None, cfg=CFG, only=None):
    """Set source_type + route_reason on every scene and download stock winners. Returns the retrieval log:
    {scene_id: ranked candidates with scores and their original keyword-search position}.
    only: re-route just these scene ids (scene regeneration); their current stock pick and every other scene's
    are excluded, and the other scenes' T2V clips count against max_ai_clips."""
    mode = mode or cfg["mode"]
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    thr = cfg["rerank_threshold"]
    max_t2v = {"all_ai": float("inf"), "stock_only": 0, "fast_demo": 0}.get(mode, cfg["max_ai_clips"])
    max_i2v = {"all_ai": float("inf"), "i2v_only": float("inf"), "fast_demo": 0}.get(mode, cfg.get("max_i2v_scenes", float("inf")))
    rec, used, t2v, i2v, log = recurring(sb), set(), 0, 0, {}
    if only is not None:
        used = {stock_key(s) for s in sb.scenes if s.source_type and s.source_type.startswith("stock") and s.provider}
        t2v = sum(s.source_type == "ai_video" for s in sb.scenes if s.id not in only)
        i2v = sum(s.source_type == "ai_image_i2v" for s in sb.scenes if s.id not in only)
    for s in sb.scenes:
        if only is not None and s.id not in only:
            continue
        if s.source_type and s.source_type.startswith("stock"):  # re-route: drop the previous stock pick
            for f in STOCK_FIELDS:
                setattr(s, f, None)
        chars = sorted(rec & set(s.characters))
        if chars and i2v >= max_i2v:
            s.source_type = "ai_image_kenburns"
            s.route_reason = (f"recurring character {', '.join(chars)}, I2V budget ({max_i2v} scenes) used: "
                              f"reference keyframe + Ken Burns keeps identity")
            continue
        if chars or mode == "i2v_only":
            i2v += 1
            s.source_type = "ai_image_i2v"
            s.route_reason = (f"recurring character {', '.join(chars)}: keyframe from the character reference + I2V keeps identity"
                              if chars else "mode i2v_only: SDXL keyframe + I2V")
            continue

        ranked = retrieve.rank(s, sb.aspect_ratio, used, cfg["results_per_query"], cfg["allow_share_alike"]) if mode in ("hybrid", "stock_only", "fast_demo") else []
        ok = [c for c in ranked if c["score"] >= thr and not c.get("filtered")]
        prefer = [c for c in ok if c["kind"] == "video"] + [c for c in ok if c["kind"] != "video"]  # a passing video beats a better photo
        if not prefer and mode == "stock_only":
            prefer = [c for c in ranked if not c.get("filtered")]  # stock_only never falls back to AI; QA flags the weak match
        best, qa_failed = None, []
        # The thumbnail score can flatter a clip: QA the downloaded file itself and move on if it fails.
        # A failed download (rate limit, dead link) also falls through. At most 3 tries per scene.
        for c in prefer[:3]:
            try:
                retrieve.use(s, c)
            except requests.RequestException as e:
                print(f"warn: {s.id} download {c['key']} failed ({e}); trying next candidate")
                continue
            if mode == "stock_only" or retrieve.qa_scene(s, thr, cfg["qa_threshold_ai"]):
                best = c
                break
            print(f"warn: {s.id} {c['key']} failed QA on the downloaded file ({s.qa_score:.3f}); trying next candidate")
            qa_failed.append(c["key"])
            for f in STOCK_FIELDS:
                setattr(s, f, None)
            s.source_type = None
        if ranked:
            log[s.id] = {"texts": retrieve.scene_texts(s), "queries": s.search_queries, "threshold": thr,
                         "chosen": best and best["key"], "qa_failed": qa_failed, "candidates": [
                             {k: c.get(k) for k in ("key", "provider", "kind", "id", "url", "title", "author", "query", "rank", "score",
                                                    "filtered", "thumb_paths")}
                             for c in ranked]}

        stock = ("no stock searched" if not ranked else
                 f"{len(qa_failed)} stock picks failed QA on the downloaded file" if qa_failed else
                 f"{len(ok)} stock candidates passed {thr} but none could be downloaded" if ok else
                 f"best stock {max([c['score'] for c in ranked if not c.get('filtered')] or [float('nan')]):.3f} < {thr} "
                 f"({len(ranked)} candidates, {sum(bool(c.get('filtered')) for c in ranked)} filtered as not footage)")
        if best:
            used.add(best["key"])
            s.route_reason = (f"stock {best['kind']} {best['provider']}:{best['id']}, SigLIP {best['score']:.3f} "
                              f"{'>=' if best['score'] >= thr else '< (stock_only)'} {thr}, best of {len(ranked)} candidates")
        elif t2v < max_t2v:
            t2v += 1
            s.source_type = "ai_video"
            s.route_reason = f"{stock}: text-to-video, AI clip {t2v} of {cfg['max_ai_clips'] if mode == 'hybrid' else 'unlimited'}"
        else:
            s.source_type = "ai_image_kenburns"
            s.route_reason = f"{stock}; text-to-video budget ({max_t2v}) used: SDXL image + Ken Burns"
    return log


if __name__ == "__main__":
    import argparse
    from engine import generate
    from engine.schema import Storyboard
    ap = argparse.ArgumentParser()
    ap.add_argument("storyboards", nargs="+")
    ap.add_argument("--mode", choices=MODES)
    a = ap.parse_args()
    try:
        generate.free()  # SigLIP needs the GPU that ComfyUI may still hold
    except requests.RequestException:
        pass
    for f in a.storyboards:
        sb = Storyboard.model_validate_json(Path(f).read_text(encoding="utf-8"))
        job = ROOT / "outputs" / sb.job_id
        if (job / "storyboard.json").exists():  # keep assets rendered earlier (e.g. Phase 3 I2V clips)
            sb = Storyboard.model_validate_json((job / "storyboard.json").read_text(encoding="utf-8"))
        job.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        log = route(sb, a.mode)
        sb.timings_s["route_retrieve"] = round(time.time() - t0, 1)
        t0 = time.time()
        failed = retrieve.qa(sb, CFG["rerank_threshold"], CFG["qa_threshold_ai"])
        sb.timings_s["qa"] = round(time.time() - t0, 1)
        (job / "storyboard.json").write_text(sb.model_dump_json(indent=2), encoding="utf-8")
        (job / "retrieval.json").write_text(json.dumps(log, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"\n{sb.job_id}  route+retrieve {sb.timings_s['route_retrieve']} s, QA {sb.timings_s['qa']} s, QA failed: {failed or 'none'}")
        for s in sb.scenes:
            q = "" if s.qa_score is None else f"qa {s.qa_score:.3f}{'' if s.qa_passed else ' FAIL'}"
            print(f"  {s.id} {s.source_type:<17} {q:<14} {s.route_reason}")
