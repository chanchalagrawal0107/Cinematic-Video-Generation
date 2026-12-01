"""Self-check for the I2V chaining rule (no GPU needed): python bench/test_generate.py"""
import sys
from pathlib import Path
from types import SimpleNamespace as S

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from engine.generate import chain_plan  # noqa: E402

scenes = [S(id="S01", characters=[], location="beach"),
          S(id="S02", characters=["a"], location="house"),
          S(id="S03", characters=["a"], location="house"),   # same place + cast, directly after → chained
          S(id="S04", characters=[], location="sea"),
          S(id="S05", characters=["a"], location="house"),   # same place but not consecutive → new keyframe
          S(id="S06", characters=["a"], location="garden")]
chars = {"a": None}
assert [(s.id, c) for s, c in chain_plan(scenes, chars)] == [("S02", False), ("S03", True), ("S05", False), ("S06", False)]
assert [(s.id, c) for s, c in chain_plan(scenes, chars, "all")] == [("S02", False), ("S03", True), ("S05", True), ("S06", True)]
assert chain_plan(scenes[:1], chars) == []
print("ok")
