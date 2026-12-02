"""Stock media retrieval with semantic reranking (README Phase 4), plus the SigLIP scorer used for QA.

Keyword search only gathers candidates: Pexels + Pixabay (need API keys) and the keyless README §3 fallbacks,
Wikimedia Commons (video) and Openverse (photos). The choice is made by SigLIP: every
candidate's frames are embedded and compared with the scene's English description + prompt, not its keywords.
"""
import hashlib
import json
import os
import re
import subprocess
import threading
import time
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache"
load_dotenv(ROOT / ".env")

SIGLIP = "google/siglip-base-patch16-224"  # Apache-2.0
LICENSES = {"pexels": "Pexels License (free commercial use, attribution not required) https://www.pexels.com/license/",
            "pixabay": "Pixabay Content License (free commercial use) https://pixabay.com/service/license-summary/"}
# Wikimedia's User-Agent policy: "<client>/<version> (<contact>) <library>/<version>"; anonymous UAs get HTTP 429.
UA = {"User-Agent": os.getenv("HTTP_USER_AGENT") or f"grids-ai-cinematic-engine/0.1 (https://github.com/chanchalagrawal0107/Cinematic-Video-Generation) python-requests/{requests.__version__}"}
ORIENT = {"16:9": ("landscape", "horizontal"), "9:16": ("portrait", "vertical"), "1:1": ("square", "all")}  # pexels, pixabay


# ---------- SigLIP scoring ----------

@lru_cache(maxsize=1)
def _siglip():
    import torch
    from transformers import AutoModel, AutoProcessor
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return AutoModel.from_pretrained(SIGLIP).to(dev).eval(), AutoProcessor.from_pretrained(SIGLIP), dev


def siglip_scores(images, text, batch=64, reduce=True):
    """Cosine similarity of each image (path or PIL) to text; a list of texts gives the mean over them
    (reduce=False: one row of per-text scores per image).
    Call generate.free() first: SigLIP shares the 6 GB GPU."""
    import torch
    from PIL import Image
    model, proc, dev = _siglip()
    texts = [text] if isinstance(text, str) else list(text)
    with torch.no_grad():
        # SigLIP was trained with max_length padding; its text tower truncates at 64 tokens.
        t = proc(text=texts, padding="max_length", truncation=True, return_tensors="pt").to(dev)
        txt = model.get_text_features(input_ids=t["input_ids"]).pooler_output  # transformers 5 returns an output object
        txt = txt / txt.norm(dim=-1, keepdim=True)
        out = []
        for i in range(0, len(images), batch):
            ims = [Image.open(x).convert("RGB") if not isinstance(x, Image.Image) else x for x in images[i:i + batch]]
            img = model.get_image_features(pixel_values=proc(images=ims, return_tensors="pt")["pixel_values"].to(dev)).pooler_output
            sims = img / img.norm(dim=-1, keepdim=True) @ txt.T
            out += sims.mean(1).tolist() if reduce else sims.tolist()
    return [round(s, 4) for s in out] if reduce else [[round(x, 4) for x in row] for row in out]


NOT_FOOTAGE = ["a video game screenshot", "a map", "a satellite image of the earth from space", "a chart or diagram",
               "a screenshot of a slide with text"]
REAL = "a photograph of a real scene"
# Pixels alone miss some (SigLIP rated a top-down 0 A.D. strategy-game capture as a real photo); free-library titles don't.
NOT_FOOTAGE_TITLE = re.compile(r"\b(gameplay|video ?game|computer game|simulation|visuali[sz]ation|animation|animated|"
                               r"render(ed|ing)?|cgi|screenshot|screencast|infographic|diagram)\b", re.I)


def not_footage(images):
    """Zero-shot SigLIP check per image: the NOT_FOOTAGE caption it matches better than REAL, else None.
    Keyword search on free libraries returns game captures, maps and NASA visualisations that can outscore real
    photos on scene text (0 A.D. gameplay scored 0.072 for 'ancient Arab city')."""
    rows = siglip_scores(images, [REAL] + NOT_FOOTAGE, reduce=False)
    return [max(zip(r[1:], NOT_FOOTAGE))[1] if max(r[1:]) > r[0] else None for r in rows]


def scene_texts(scene):
    """What a visual must match: the concrete shot description and the full English prompt (never the keywords)."""
    return [scene.description, scene.prompt]


def frame_at(video, frac):
    """One frame of a video at frac (0..1) of its length, as a PIL image."""
    from PIL import Image
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(video)],
                               capture_output=True, text=True).stdout)
    png = CACHE / "frames" / f"{hashlib.sha1(f'{Path(video).resolve()}{Path(video).stat().st_mtime}'.encode()).hexdigest()}_{int(frac * 100)}.png"
    png.parent.mkdir(parents=True, exist_ok=True)
    # last frame: decode the final 0.5 s and keep overwriting (a seek near the end can land past the last frame)
    seek = ["-sseof", "-0.5", "-i", str(video), "-update", "1"] if frac >= 1 else ["-ss", f"{dur * frac:.2f}", "-i", str(video), "-frames:v", "1"]
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *seek, str(png)], check=True)
    return Image.open(png).convert("RGB")


def qa(sb, stock_threshold, ai_threshold):
    """Score every scene's final visual against its scene text. Videos are scored on their first, middle and last
    frames and keep the worst (I2V drift shows up at the end of a clip). AI visuals get their own threshold: they were
    generated from that very prompt, so they score higher than stock does. Sets qa_score / qa_passed; returns failures."""
    return [s.id for s in sb.scenes if s.asset_path and Path(s.asset_path).exists()
            and not qa_scene(s, stock_threshold, ai_threshold)]


def qa_scene(s, stock_threshold, ai_threshold):
    """QA one scene's visual (see qa); returns qa_passed."""
    video = s.source_type in ("stock_video", "ai_video", "ai_image_i2v")
    frames = [frame_at(s.asset_path, f) for f in (0, 0.5, 1.0)] if video else [s.asset_path]
    s.qa_score = min(siglip_scores(frames, scene_texts(s)))
    s.qa_passed = s.qa_score >= (stock_threshold if s.source_type.startswith("stock") else ai_threshold)
    return s.qa_passed
    return failed


# ---------- providers (keyword search → candidates) ----------

def _get_json(url, params, headers=None):
    """GET with a 24 h on-disk cache (Pixabay's API terms ask for it; it also spares Pexels' 200 requests/hour)."""
    f = CACHE / "api" / (hashlib.sha1(json.dumps([url, params], sort_keys=True).encode()).hexdigest() + ".json")
    if f.exists() and time.time() - f.stat().st_mtime < 86400:
        return json.loads(f.read_text(encoding="utf-8"))
    r = requests.get(url, params=params, headers=headers or UA, timeout=30)
    r.raise_for_status()
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(r.text, encoding="utf-8")
    return r.json()


def _fits(w, h, aspect):
    """Aspect-ratio band: panoramas and strips would be mostly cropped away (Openverse 'wide' includes 5:1 panoramas)."""
    lo, hi = {"16:9": (1.25, 2.4), "9:16": (1 / 2.4, 0.8), "1:1": (0.75, 1.33)}[aspect]
    return lo <= w / h <= hi


def _pexels(kind, q, aspect, n):
    key = os.getenv("PEXELS_API_KEY")
    if not key:
        return []
    url = "https://api.pexels.com/videos/search" if kind == "video" else "https://api.pexels.com/v1/search"
    js = _get_json(url, {"query": q, "per_page": n, "orientation": ORIENT[aspect][0]}, {"Authorization": key})
    out = []
    for rank, x in enumerate(js.get("videos" if kind == "video" else "photos", [])):
        c = dict(provider="pexels", kind=kind, id=x["id"], url=x["url"], w=x["width"], h=x["height"], query=q, rank=rank,
                 title=x.get("alt") or x["url"])
        if kind == "video":
            files = [f for f in x["video_files"] if f.get("file_type") == "video/mp4" and f.get("width")]
            if not files:
                continue
            pics = [p["picture"] for p in x.get("video_pictures", [])]  # Pexels' own frames spread over the clip
            c.update(author=x["user"]["name"], duration=x.get("duration"), thumbs=[x["image"]] + pics[len(pics) // 2:][:1] + pics[-1:],
                     download=min(files, key=lambda f: abs(f["width"] - 1280))["link"])  # ~720p: enough for the export
        else:
            c.update(author=x["photographer"], thumbs=[x["src"]["medium"]], download=x["src"]["large2x"])
        out.append(c)
    return out


def _pixabay(kind, q, aspect, n):
    key = os.getenv("PIXABAY_API_KEY")
    if not key:
        return []
    params = {"key": key, "q": q[:100], "per_page": max(3, n), "safesearch": "true"}
    if kind == "photo":
        params.update(image_type="photo", orientation=ORIENT[aspect][1])
    js = _get_json("https://pixabay.com/api/videos/" if kind == "video" else "https://pixabay.com/api/", params)
    out = []
    for rank, x in enumerate(js.get("hits", [])):
        c = dict(provider="pixabay", kind=kind, id=x["id"], url=x["pageURL"], author=x["user"], query=q, rank=rank,
                 title=x.get("tags", ""))
        if kind == "video":
            v = x["videos"]
            f = v.get("medium") if v.get("medium", {}).get("url") else v["large"]
            d = x.get("duration") or 5
            # Pixabay gives one poster; two more frames are grabbed from the tiny preview file (the "#t=" fragment).
            c.update(w=f["width"], h=f["height"], duration=d, download=f["url"],
                     thumbs=[f["thumbnail"], f"{v['tiny']['url']}#t={d * 0.5:.1f}", f"{v['tiny']['url']}#t={d * 0.9:.1f}"])
            if not _fits(c["w"], c["h"], aspect):  # the video API has no orientation filter
                continue
        else:
            c.update(w=x["imageWidth"], h=x["imageHeight"], thumbs=[x["webformatURL"]], download=x["largeImageURL"])
        out.append(c)
    return out


def _commons(kind, q, aspect, n):
    """Wikimedia Commons videos (no key). Every file carries its own free licence; attribution is required."""
    js = _get_json("https://commons.wikimedia.org/w/api.php", {
        "action": "query", "format": "json", "generator": "search", "gsrnamespace": 6, "gsrsearch": f"{q} filetype:video",
        "gsrlimit": n, "prop": "videoinfo", "viprop": "url|size|mime|extmetadata|derivatives", "viurlwidth": 640})
    out = []
    for p in sorted(js.get("query", {}).get("pages", {}).values(), key=lambda p: p.get("index", 0)):
        v = p["videoinfo"][0]
        meta = {k: re.sub(r"<[^>]+>", "", str(m.get("value", ""))).strip() for k, m in v.get("extmetadata", {}).items()}
        lic = meta.get("LicenseShortName", "")
        if not re.match(r"(CC0|Public domain|PD|CC BY(-SA)? \d)", lic, re.I) or not _fits(v["width"], v["height"], aspect):
            continue  # GFDL & co. are not simple enough to clear for commercial use
        derivs = [d for d in v.get("derivatives", []) if d.get("width")] or [{"src": v["url"], "width": v["width"]}]
        small = min(derivs, key=lambda d: d["width"])["src"]  # ffmpeg grabs the extra frames from the smallest file
        d = v.get("duration") or 5
        out.append(dict(provider="commons", kind=kind, id=p["pageid"], url=v["descriptionurl"], title=p["title"], author=meta.get("Artist", "unknown")[:120],
                        w=v["width"], h=v["height"], duration=d, query=q, rank=len(out),
                        license=f"{lic} {meta.get('LicenseUrl', '')}".strip(), share_alike="SA" in lic.upper(),
                        thumbs=[v["thumburl"], f"{small}#t={d * 0.5:.1f}", f"{small}#t={d * 0.9:.1f}"],
                        download=min(derivs, key=lambda d: abs(d["width"] - 1280))["src"]))
    return out


def _openverse(kind, q, aspect, n):
    """Openverse photos (no key; Flickr, Wikimedia, museums…), restricted to licences allowing commercial use + edits."""
    js = _get_json("https://api.openverse.org/v1/images/", {"q": q, "page_size": n, "license_type": "commercial,modification",
                   "aspect_ratio": {"16:9": "wide", "9:16": "tall", "1:1": "square"}[aspect]})
    out = []
    for x in js.get("results", []):
        lic = {"cc0": "CC0", "pdm": "Public Domain Mark"}.get(x["license"], f"CC {x['license'].upper()}")
        out.append(dict(provider="openverse", kind=kind, id=x["id"], url=x["foreign_landing_url"], title=x.get("title") or "", author=x.get("creator") or "unknown",
                        w=x.get("width") or 0, h=x.get("height") or 0, query=q, rank=len(out),
                        license=f"{lic} {x.get('license_version') or ''} {x.get('license_url') or ''} (via {x.get('source')})".replace("  ", " "),
                        share_alike="sa" in x["license"], thumbs=[x["thumbnail"]], download=x["url"]))
    return out


PROVIDERS = [(_pexels, ("video", "photo")), (_pixabay, ("video", "photo")), (_commons, ("video",)), (_openverse, ("photo",))]


_WIKIMEDIA = threading.Semaphore(2)  # upload/thumb.wikimedia.org answer bursts with HTTP 429


def _thumb(u):
    """Download (or ffmpeg-grab, for 'url#t=sec') one thumbnail into the cache. None if it still fails after 3 tries."""
    f = CACHE / "thumbs" / (hashlib.sha1(u.encode()).hexdigest() + ".jpg")
    if f.exists():
        return f
    f.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            with _WIKIMEDIA if "wikimedia.org" in u else nullcontext():
                if "#t=" in u:
                    src, t = u.split("#t=")
                    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-user_agent", UA["User-Agent"], "-ss", t, "-i", src,
                                    "-frames:v", "1", "-vf", "scale=384:-2", str(f)], check=True, capture_output=True, timeout=60)
                else:
                    r = requests.get(u, headers=UA, timeout=30)
                    r.raise_for_status()
                    f.write_bytes(r.content)
            return f
        except Exception:  # one broken thumbnail must not sink the scene
            f.unlink(missing_ok=True)
            time.sleep(2 ** (attempt + 1))
    return None


# ---------- rerank + download ----------

def rank(scene, aspect="16:9", exclude=(), n=10, allow_share_alike=True, top_videos=6):
    """All candidates for a scene's search_queries, best first by SigLIP score. Each candidate keeps its keyword-search
    position (query, rank) so the log shows what the reranker overruled. exclude = keys already used in this job.
    allow_share_alike=False drops CC BY-SA assets (a video using one must itself be shared under BY-SA)."""
    def search(job):
        provider, kind, q = job
        try:
            return provider(kind, q, aspect, n)
        except requests.RequestException as e:  # one provider down / rate-limited: carry on with the other
            print(f"warn: {provider.__name__[1:]} {kind} {q!r}: {e}")
            return []
    jobs = [(p, k, q) for q in scene.search_queries for p, kinds in PROVIDERS for k in kinds]
    with ThreadPoolExecutor(8) as ex:
        found = [c for cs in ex.map(search, jobs) for c in cs]
    cands = {}
    for c in found:  # the same asset can come back for several queries: keep its best keyword rank
        c["key"] = f"{c['provider']}:{c['kind']}:{c['id']}"
        if c.get("w") and c.get("h") and not _fits(c["w"], c["h"], aspect):
            continue
        if c["key"] not in exclude and (allow_share_alike or not c.get("share_alike")) and (c["key"] not in cands or c["rank"] < cands[c["key"]]["rank"]):
            cands[c["key"]] = c
    cands = list(cands.values())
    # Pass 1: one frame per candidate. Pass 2: the other frames only for the best videos (Wikimedia throttles bursts).
    texts = scene_texts(scene)
    with ThreadPoolExecutor(16) as ex:
        for c, p in zip(cands, ex.map(lambda c: _thumb(c["thumbs"][0]), cands)):
            c["thumb_paths"] = [str(p)] if p else []
    cands = [c for c in cands if c["thumb_paths"]]
    _score(cands, texts)
    for c, why in zip(cands, not_footage([c["thumb_paths"][0] for c in cands]) if cands else []):
        m = NOT_FOOTAGE_TITLE.search(c.get("title", "").replace("_", " "))
        c["filtered"] = f"title says '{m.group(0)}'" if m else why  # kept in the log, never chosen
    top = [c for c in sorted(cands, key=lambda c: -c["score"]) if c["kind"] == "video" and len(c["thumbs"]) > 1 and not c["filtered"]][:top_videos]
    with ThreadPoolExecutor(4) as ex:
        for c, extra in zip(top, ex.map(lambda c: [p for p in map(_thumb, c["thumbs"][1:]) if p], top)):
            c["thumb_paths"] += [str(p) for p in extra]
    _score(top, texts)
    return sorted(cands, key=lambda c: -c["score"])


def _score(cands, texts):
    """Candidate score = mean SigLIP score over its frames."""
    flat = [p for c in cands for p in c["thumb_paths"]]
    scores = iter(siglip_scores(flat, texts)) if flat else iter(())
    for c in cands:
        c["score"] = round(sum(next(scores) for _ in c["thumb_paths"]) / len(c["thumb_paths"]), 4)


_REFUSED = set()  # hosts that kept answering 429 this run: fail fast instead of waiting on every winner


def download(c):
    """Winner → cache/<provider>/<id>.<ext> (stream; reused across jobs)."""
    ext = Path(c["download"].split("?")[0]).suffix.lstrip(".").lower() or ("mp4" if c["kind"] == "video" else "jpg")
    f = CACHE / c["provider"] / f"{c['id']}.{ext}"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".part")
        host = c["download"].split("/")[2]
        if host in _REFUSED:
            raise requests.HTTPError(f"{host} is rate-limiting this client (429); skipped")
        for attempt in range(3):
            with requests.get(c["download"], headers=UA, stream=True, timeout=120) as r:
                if r.status_code == 429 and attempt < 2:  # Wikimedia rate limit: wait as told, then retry
                    time.sleep(min(int(r.headers.get("Retry-After") or 10), 60))
                    continue
                if r.status_code == 429:
                    _REFUSED.add(host)
                r.raise_for_status()
                with open(tmp, "wb") as out:
                    for chunk in r.iter_content(1 << 20):
                        out.write(chunk)
                break
        tmp.replace(f)
    return f


def use(scene, c):
    """Record a stock winner in the scene (README Phase 4: provider, id, url, author, licence, score)."""
    scene.asset_path = str(download(c))
    scene.source_type = "stock_video" if c["kind"] == "video" else "stock_image"
    scene.provider, scene.source_url, scene.author = f"{c['provider']}:{c['id']}", c["url"], c["author"]
    scene.license, scene.qa_score = c.get("license") or LICENSES[c["provider"]], c["score"]
