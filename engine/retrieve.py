"""Media retrieval + semantic scoring. Phase 3 needs only the SigLIP scorer (best-of-N reference pick, QA);
Phase 4 adds Pexels/Pixabay search and reranking on top of it.
"""
from functools import lru_cache

SIGLIP = "google/siglip-base-patch16-224"  # Apache-2.0


@lru_cache(maxsize=1)
def _siglip():
    import torch
    from transformers import AutoModel, AutoProcessor
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return AutoModel.from_pretrained(SIGLIP).to(dev).eval(), AutoProcessor.from_pretrained(SIGLIP), dev


def siglip_scores(images, text):
    """Cosine similarity of each image (path or PIL) to text. Call generate.free() first: shares the 6 GB GPU."""
    import torch
    from PIL import Image
    model, proc, dev = _siglip()
    ims = [Image.open(i).convert("RGB") if not isinstance(i, Image.Image) else i for i in images]
    # SigLIP was trained with max_length padding; its text tower truncates at 64 tokens.
    inp = proc(text=[text], images=ims, padding="max_length", truncation=True, return_tensors="pt").to(dev)
    with torch.no_grad():
        img = model.get_image_features(pixel_values=inp["pixel_values"]).pooler_output  # transformers 5 returns an output object
        txt = model.get_text_features(input_ids=inp["input_ids"]).pooler_output
    img, txt = img / img.norm(dim=-1, keepdim=True), txt / txt.norm(dim=-1, keepdim=True)
    return [round(float(s), 4) for s in (img @ txt.T).squeeze(1)]
