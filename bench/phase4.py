"""Phase 4 evidence, read from outputs/<job>/retrieval.json (written by `python -m engine.router ...`).

    python bench/phase4.py sheet 03_water_cycle_ar     → docs/img/rerank_<job>.jpg (winner vs rejected keyword hits)
    python bench/phase4.py rejected 03_water_cycle_ar  → log of providers' top keyword hits the reranker threw out
    python bench/phase4.py pairs 03_water_cycle_ar ... → bench/out/calib_pairs.jpg + calib_pairs.json (20 pairs to label)
"""
import json
import random
import sys

from PIL import Image, ImageDraw, ImageFont

from smoke import OUT, ROOT
from phase3 import IMG, grid


def load(job):
    return json.loads((ROOT / "outputs" / job / "retrieval.json").read_text(encoding="utf-8"))


def tile(c, note):
    im = Image.open(c["thumb_paths"][len(c["thumb_paths"]) // 2]).convert("RGB")
    im = im.resize((im.width * 240 // im.height, 240))
    d = ImageDraw.Draw(im)
    note = f"FILTERED ({c['filtered']})" if c.get("filtered") else note
    text = f"{note}  SigLIP {c['score']:.3f}\n{c['provider']} {c['kind']} #{c['rank'] + 1} for '{c['query']}'"
    d.rectangle((0, 0, im.width, 46), fill="black")
    d.multiline_text((6, 3), text, fill="white", font=ImageFont.load_default(size=15))
    return im


def keyword_misses(scene_log):
    """Providers' #1 keyword hits that the reranker rejected (below threshold or filtered as not footage), worst first."""
    return sorted([c for c in scene_log["candidates"] if c["rank"] == 0 and (c["score"] < scene_log["threshold"] or c.get("filtered"))],
                  key=lambda c: c["score"])


def sheet(job):
    rows = []
    for sid, sl in load(job).items():
        cands = sl["candidates"]
        chosen = next((c for c in cands if c["key"] == sl["chosen"]), None)
        runners = [c for c in cands if c is not chosen and not c.get("filtered")][:1]
        misses = keyword_misses(sl)[:2]
        ims = ([tile(chosen, "CHOSEN")] if chosen else []) + [tile(c, "runner-up") for c in runners] + [tile(c, "REJECTED") for c in misses]
        rows.append((f"{sid}\n{len(cands)} candidates\n" + "\n".join(q[:28] for q in sl["queries"]), ims))
    print(grid(rows, IMG / f"rerank_{job}.jpg", cell_h=240, label_w=250))


def rejected(job):
    for sid, sl in load(job).items():
        for c in keyword_misses(sl):
            print(f"{sid} {'FILTERED (' + c['filtered'] + ')' if c.get('filtered') else 'REJECTED'} {c['provider']} {c['kind']} {c['id']} (keyword #{c['rank'] + 1} for '{c['query']}') "
                  f"SigLIP {c['score']:.3f} < {sl['threshold']}  {c['url']}")


def pairs(*jobs, n=20, seed=0):
    """n (scene, candidate) pairs spread evenly over the score range, for hand-labelling the threshold."""
    allc = [(job, sid, sl["texts"][0], c) for job in jobs for sid, sl in load(job).items() for c in sl["candidates"]]
    allc.sort(key=lambda x: x[3]["score"])
    random.seed(seed)
    picks = [random.choice(allc[i * len(allc) // n:(i + 1) * len(allc) // n]) for i in range(n)]
    random.shuffle(picks)  # labeller must not see the score order
    out = [{"n": i + 1, "job": j, "scene": sid, "description": d, "key": c["key"], "url": c["url"], "score": c["score"],
            "thumb": c["thumb_paths"][len(c["thumb_paths"]) // 2], "relevant": None} for i, (j, sid, d, c) in enumerate(picks)]
    (OUT / "calib_pairs.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    font = ImageFont.load_default(size=14)
    rows = []
    for p in out:  # one row per pair: thumbnail + the scene text it must match (score hidden)
        im = Image.open(p["thumb"]).convert("RGB")
        im = im.resize((im.width * 200 // im.height, 200))
        txt = Image.new("RGB", (700, 200), "white")
        words, line, lines = p["description"].split(), "", []
        for w in words:
            line = f"{line} {w}".strip()
            if len(line) > 80:
                lines.append(line)
                line = ""
        ImageDraw.Draw(txt).multiline_text((8, 8), f"#{p['n']} {p['job']} {p['scene']}\n" + "\n".join(lines + [line]), fill="black", font=font)
        rows.append((f"#{p['n']}", [im, txt]))
    print(grid(rows, OUT / "calib_pairs.jpg", cell_h=200, label_w=60))


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
