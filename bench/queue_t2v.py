"""Phase 1 step 5 — overnight T2V queue for Samples 01 and 04 (hand-written prompts; Phase 2 replaces them with LLM storyboards).

Usage: python bench/queue_t2v.py [frames] [steps]   → bench/out/queue/<id>.mp4, rows appended to bench/results.jsonl
"""
import sys

from smoke import NEG, OUT, _video  # same timing/VRAM recording as the smoke tests

FISHERMAN = "a weathered Arab fisherman in his fifties, short grey beard, white knitted cap, faded blue tunic"
EXPLORER = "a young explorer in a khaki shirt and brown backpack"
SHOTS = {
    "s01_village_dawn": "cinematic wide establishing shot of a small whitewashed coastal village on a hill above a calm sea at dawn, "
                        "golden sunrise, soft morning mist, slow dolly in, photorealistic, 35mm film",
    "s01_leaves_house": f"medium shot, {FISHERMAN} steps out of a small stone house carrying fishing nets over his shoulder, "
                        "sea in the background, warm golden morning light, handheld tracking shot, photorealistic",
    "s01_wooden_boat": "close-up of an old wooden fishing boat resting on wet sand at the shoreline, golden sunlight reflecting "
                       "on the water surface, gentle waves, shallow depth of field, slow pan",
    "s01_sails_horizon": "wide aerial shot of a small wooden fishing boat sailing calmly toward the sunrise horizon, "
                         "flocks of seabirds flying over the sea, golden light on calm water, cinematic",
    "s04_forest_walk": f"tracking shot following {EXPLORER} walking through a dense forest of towering trees, morning mist, "
                       "sunbeams filtering through branches, cinematic, photorealistic",
    "s04_waterfall": "wide cinematic shot of a hidden waterfall cascading into a crystal-clear turquoise lake surrounded by "
                     "lush forest, morning light, slow dolly forward, photorealistic",
}

if __name__ == "__main__":
    frames = int(sys.argv[1]) if len(sys.argv) > 1 else 49
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    for i, (name, prompt) in enumerate(SHOTS.items()):
        if (OUT / "queue" / f"{name}.mp4").exists():  # resumable: skip clips already rendered
            continue
        _video(f"queue/{name}", "wan2.1-t2v-1.3B-fp16", "t2v_wan21", 16,
               dict(prompt=prompt, negative=NEG, width=832, height=480, frames=frames, steps=steps, seed=1000 + i))
    print("queue done:", OUT / "queue")
