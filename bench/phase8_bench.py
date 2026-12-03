"""Phase 8 benchmark: the same prompts on every model that runs locally (README Phase 8 step 2).

Prompt p1 (fisherman) was measured in Phase 1 with exactly these settings (bench/smoke.py), so only p2 and p3 run here.
Per prompt: SDXL image → Wan2.1 T2V → LTX T2V → Wan2.2 I2V and LTX I2V from that SDXL image. Same seed (42), same
frames/steps as Phase 1. Rows → bench/results.jsonl (test = bench_<prompt>_<model>); notebooks/02 reads them.

Usage (ComfyUI running): python bench/phase8_bench.py [p2 p3]
"""
import sys

from smoke import NEG, OUT, _video, generate, record

PROMPTS = {
    "p2": ("cinematic wide shot of a bustling traditional Arab souk street at dusk, merchants beside colourful fabric "
           "stalls, warm lantern light, people walking, 35mm film look",
           "people walk slowly between the stalls, fabrics sway gently, camera slowly pushes in"),
    "p3": ("slow motion close-up of raindrops falling on a calm river, ripples spreading across the water, overcast sky, "
           "cinematic, 35mm film look",
           "raindrops keep falling and ripples spread across the river, static camera"),
}


def bench(pid):
    prompt, motion = PROMPTS[pid]
    img = {}

    def sdxl():
        paths, secs = generate.run("t2i_sdxl", OUT / f"bench_{pid}_sdxl", prefix=f"bench_{pid}_sdxl",
                                   prompt=prompt, negative=NEG, width=1024, height=576, seed=42)
        img["path"] = paths[0]
        return str(paths[0]), {"comfy_seconds": round(secs, 1)}
    record(f"bench_{pid}_t2i", "sdxl-base-1.0", dict(prompt=prompt, width=1024, height=576, seed=42), sdxl)
    generate.free()

    _video(f"bench_{pid}_wan21_t2v", "wan2.1-t2v-1.3B-fp16", "t2v_wan21", 16,
           dict(prompt=prompt, negative=NEG, width=832, height=480, frames=33, steps=30, seed=42))
    _video(f"bench_{pid}_ltx_t2v", "ltxv-2b-0.9.8-distilled-fp8", "t2v_ltx", 24,
           dict(prompt=prompt, negative=NEG, width=768, height=512, frames=49, steps=8, seed=42))
    if "path" not in img:
        return  # no SDXL image: the I2V rows can't run (the failed t2i row says why)
    up = generate.upload_image(img["path"])
    _video(f"bench_{pid}_wan22_i2v", "wan2.2-ti2v-5B-Q4_K_M-gguf", "i2v_wan22", 24,
           dict(prompt=motion, negative=NEG, width=832, height=480, frames=33, steps=20, seed=42), image=up)
    _video(f"bench_{pid}_ltx_i2v", "ltxv-2b-0.9.8-distilled-fp8", "i2v_ltx", 24,
           dict(prompt=motion, negative=NEG, width=768, height=448, frames=49, steps=8, seed=42), image=up)


if __name__ == "__main__":
    for pid in sys.argv[1:] or list(PROMPTS):
        bench(pid)
