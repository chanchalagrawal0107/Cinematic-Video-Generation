"""Self-check for the router rules with retrieval stubbed out (no network, no GPU): python bench/test_router.py"""
import sys
from pathlib import Path
from types import SimpleNamespace as S

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from engine import retrieve, router  # noqa: E402

STOCK = {"S02": 0.15, "S03": 0.04, "S04": 0.05, "S05": 0.06}  # best stock score per scene
retrieve.rank = lambda s, aspect, used, n, sa: [{"key": f"pexels:video:{s.id}", "provider": "pexels", "kind": "video", "id": s.id,
                                            "url": "", "author": "", "query": "", "rank": 0, "score": STOCK.get(s.id, 0.0), "filtered": None, "thumb_paths": []}]
retrieve.use = lambda s, c: setattr(s, "source_type", "stock_video")
retrieve.scene_texts = lambda s: []
retrieve.qa_scene = lambda s, stock_thr, ai_thr: True


def board():
    sc = lambda i, chars=(): S(id=i, characters=list(chars), source_type=None, route_reason=None, search_queries=[])
    return S(aspect_ratio="16:9", characters=[S(id="salem"), S(id="cat")],
             scenes=[sc("S01", ["salem"]), sc("S02"), sc("S03"), sc("S04", ["cat"]), sc("S05"), sc("S06", ["salem"])])


cfg = {"rerank_threshold": 0.10, "max_ai_clips": 1, "results_per_query": 10, "allow_share_alike": True, "qa_threshold_ai": 0.10}
types = lambda sb: [s.source_type for s in sb.scenes]

sb = board()
router.route(sb, "hybrid", cfg)  # cat appears once → not recurring → goes through stock/AI rules
assert types(sb) == ["ai_image_i2v", "stock_video", "ai_video", "ai_image_kenburns", "ai_image_kenburns", "ai_image_i2v"], types(sb)
assert all(s.route_reason for s in sb.scenes)

sb = board()
router.route(sb, "stock_only", cfg)
assert types(sb)[1:5] == ["stock_video"] * 4, types(sb)

sb = board()
router.route(sb, "all_ai", cfg)
assert types(sb)[1:5] == ["ai_video"] * 4, types(sb)

_rank = retrieve.rank  # a high-scoring candidate flagged as not-footage (game capture, map…) is never chosen
retrieve.rank = lambda *a: [dict(c, filtered="a video game screenshot") for c in _rank(*a)]
sb = board()
router.route(sb, "hybrid", cfg)
assert types(sb)[1] == "ai_video", types(sb)
retrieve.rank = _rank

retrieve.qa_scene = lambda s, stock_thr, ai_thr: setattr(s, "qa_score", 0.0) or False  # downloaded file fails QA
sb = board()
router.route(sb, "hybrid", cfg)
assert types(sb)[1] == "ai_video" and "failed QA" in sb.scenes[1].route_reason, sb.scenes[1].route_reason
retrieve.qa_scene = lambda s, stock_thr, ai_thr: True

sb = board()
router.route(sb, "i2v_only", cfg)
assert set(types(sb)) == {"ai_image_i2v"}

sb = board()  # I2V budget of 1: salem's second scene keeps identity through a reference keyframe + Ken Burns
router.route(sb, "hybrid", {**cfg, "max_i2v_scenes": 1})
assert (types(sb)[0], types(sb)[5]) == ("ai_image_i2v", "ai_image_kenburns") and "budget" in sb.scenes[5].route_reason

sb = board()  # educational text: a recurring subject is generic, so it goes through stock like any scene
sb.analysis = S(content_type="educational")
router.route(sb, "hybrid", cfg)
assert "ai_image_i2v" not in types(sb), types(sb)

sb = board()  # fast_demo: no I2V and no T2V at all
router.route(sb, "fast_demo", cfg)
assert "ai_image_i2v" not in types(sb) and "ai_video" not in types(sb), types(sb)
print("ok")
