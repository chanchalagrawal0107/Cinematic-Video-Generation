"""Phase 3 evidence: Sample 06 consistency demo + contact sheet, and the cinematic prompt study (PDF §3.5).

Usage (project venv, ComfyUI running):
    python bench/phase3.py consistency     → outputs/06_character_en[/_chain]/, docs/img/consistency_06.jpg
    python bench/phase3.py prompt_study    → bench/out/prompt_study/, docs/img/prompt_study.jpg
Timings/VRAM rows go to bench/results.jsonl (same recorder as the smoke tests).
"""
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from smoke import OUT, ROOT, record
from engine import generate, retrieve
from engine.schema import Storyboard

IMG = ROOT / "docs" / "img"
S06 = ROOT / "samples" / "storyboards" / "06_character_en.json"


def frame_at(mp4, frac):
    """One frame of a clip at frac (0..1) of its length, as a PIL image."""
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(mp4)],
                               capture_output=True, text=True).stdout)
    png = Path(mp4).with_suffix(f".{int(frac * 100)}.png")
    # last frame: decode the final 0.5 s and keep overwriting (a seek near the end can land past the last frame)
    seek = ["-sseof", "-0.5", "-i", str(mp4), "-update", "1"] if frac >= 1 else ["-ss", f"{dur * frac:.2f}", "-i", str(mp4), "-frames:v", "1"]
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *seek, str(png)], check=True)
    return Image.open(png).convert("RGB")


def grid(rows, out, cell_h=270, label_w=260):
    """rows = [(label, [PIL images or None])] → labelled JPEG grid."""
    font = ImageFont.load_default(size=18)
    widths = [max((r[1][i].width * cell_h // r[1][i].height) for r in rows if i < len(r[1]) and r[1][i])
              for i in range(max(len(r[1]) for r in rows))]
    sheet = Image.new("RGB", (label_w + sum(widths), cell_h * len(rows)), "white")
    d = ImageDraw.Draw(sheet)
    for y, (label, ims) in enumerate(rows):
        d.multiline_text((10, y * cell_h + 10), label, fill="black", font=font, spacing=6)
        x = label_w
        for w, im in zip(widths, ims):
            if im:
                sheet.paste(im.resize((im.width * cell_h // im.height, cell_h)), (x, y * cell_h))
            x += w
    IMG.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=88)
    return out


def consistency(frames=49):
    """Sample 06: reference → IP-Adapter keyframe → I2V for the 3 scenes; then the same 3 scenes with every clip
    chained from the previous clip's last frame (the README fallback), for comparison."""
    runs = {}
    for chain, job in [("auto", "06_character_en"), ("all", "06_character_en_chain")]:
        jd = ROOT / "outputs" / job
        if (jd / "storyboard.json").exists():  # resumable: this run already rendered
            runs[chain] = (Storyboard.model_validate_json((jd / "storyboard.json").read_text(encoding="utf-8")), jd)
            continue
        sb = Storyboard.model_validate_json(S06.read_text(encoding="utf-8"))
        if chain == "all":  # same reference as the main run, so only the method differs
            jd.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / "outputs" / "06_character_en" / "char_salem.png", jd / "char_salem.png")

        def fn():
            t = generate.character_scenes(sb, jd, frames, chain=chain)
            sb.timings_s.update(t)
            (jd / "storyboard.json").write_text(sb.model_dump_json(indent=2), encoding="utf-8")
            return str(jd), {"timings": t}
        record(f"consistency_06_{chain}", "sdxl+ip-adapter-plus -> wan2.2-ti2v-5b", {"frames": frames, "chain": chain}, fn)
        runs[chain] = (sb, jd)

    sb, jd = runs["auto"]
    sbc, jdc = runs["all"]
    scenes = [s for s in sb.scenes if s.asset_path]
    ref = Image.open(jd / "char_salem.png").convert("RGB")
    rows = [("Reference + IP-Adapter\nkeyframes", [ref] + [Image.open(jd / f"keyframe_{s.id}.png").convert("RGB") for s in scenes]),
            ("Keyframe -> I2V\nlast frame", [None] + [frame_at(s.asset_path, 1.0) for s in scenes]),
            ("Fallback: last-frame\nchain, last frame", [None] + [frame_at(s.asset_path, 1.0) for s in sbc.scenes if s.asset_path])]
    print("contact sheet:", grid(rows, IMG / "consistency_06.jpg"))
    generate.free()
    # SigLIP: does each final frame still match its own scene description?
    for name, b in [("keyframe->i2v", sb), ("chain", sbc)]:
        for s in [s for s in b.scenes if s.asset_path]:
            print(name, s.id, retrieve.siglip_scores([frame_at(s.asset_path, 0.5)], s.description))


# Same scene, four prompt levels (PDF §3.5). Fixed seed, so only the prompt changes.
PLAIN = "a fisherman walks to his boat on the beach in the morning"
CAMERA = PLAIN + ", wide shot, slow tracking shot following him from behind"
LIGHT = CAMERA + ", golden hour backlight, low sun flare on calm sea, 35mm lens, shallow depth of field, film grain, photorealistic"
VARIANTS = [("1 plain", PLAIN, ""), ("2 + camera move", CAMERA, ""), ("3 + lighting & lens", LIGHT, ""),
            ("4 + negative prompt", LIGHT, generate.NEG + ", cartoon, oversaturated, static image, frozen")]
TRUTH = "a fisherman walking towards a wooden boat on a beach at sunrise, golden light"


def prompt_study(frames=33):
    d = OUT / "prompt_study"
    rows = []
    for i, (name, prompt, neg) in enumerate(VARIANTS, 1):
        mp4 = d / f"v{i}.mp4"
        if not mp4.exists():  # resumable
            record(f"prompt_study_v{i}", "wan2.1-t2v-1.3B-fp16", {"prompt": prompt, "negative": neg, "frames": frames, "seed": 7},
                   lambda: (str(generate.t2v(prompt, mp4, neg, seed=7, frames=frames)), {}))
            generate.free()
        ims = [frame_at(mp4, f) for f in (0.0, 0.5, 1.0)]
        score = retrieve.siglip_scores([ims[1]], TRUTH)[0]
        rows.append((f"{name}\nSigLIP {score:.3f}", ims))
    print("prompt grid:", grid(rows, IMG / "prompt_study.jpg", cell_h=240))


if __name__ == "__main__":
    for task in sys.argv[1:]:
        globals()[task]()
