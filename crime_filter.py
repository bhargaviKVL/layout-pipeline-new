"""
crime_filter.py - segment newspaper pages, then keep ONLY the articles that are
about police / crime / law, judged by Gemini.

Pipeline per page:
  1. SEG model    -> article regions (the grouping)
  2. BLOCK model  -> Body/Title/Picture/Advertising labels (used for ad cleanup)
  3. PREFILTER    -> drop obvious non-articles (junk shape / too small / mostly
                     white) so we don't waste Gemini calls on them
  4. GEMINI       -> for each remaining region, classify relevance to
                     police/crime/law as  true | partial | false
  5. OUTPUT       -> crop+save ONLY true/partial; write page.json for EVERY
                     detected layout; draw an _overview.jpg

Input can be a single image, a folder of page images, a single PDF, or a folder
of PDFs (PDFs are rendered with fitz first).

Usage:
  venv_layoutparser\\Scripts\\python.exe crime_filter.py <file_or_folder> [options]

Options:
  --out DIR         output root (default: crime_articles)
  --maxside N       PDF render long-edge px (default: 3000)
  --conf F          seg confidence (default: 0.25)
  --model NAME      Gemini model (default: gemini-2.5-flash)
  --workers N       parallel Gemini calls (default: 8)
  --no-partial      save only 'true' (skip 'partial')
  --send-all        also send geometry-junk regions to Gemini (default: skip them)

Env: GEMINI_API_KEY overrides the embedded key.
"""

import argparse
import base64
import io
import json
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageDraw

Image.MAX_IMAGE_PIXELS = None

# ----- Gemini -----
def _load_api_key():
    """Key from env GEMINI_API_KEY, else an untracked .gemini_key file next to this script."""
    k = os.environ.get("GEMINI_API_KEY")
    if k:
        return k.strip()
    kf = Path(__file__).with_name(".gemini_key")
    if kf.exists():
        return kf.read_text(encoding="utf-8").strip()
    return ""

API_KEY = _load_api_key()
DEFAULT_MODEL = "gemini-2.5-flash"   # NOTE: there is no "Gemini 3.5 Flash"; 2.5 is the newest Flash
ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"

PROMPT = (
    "You are shown ONE article cropped from an Indian newspaper page. The text may be in "
    "Telugu, English, or Urdu. Decide whether this article is about POLICE, CRIME, LAW, "
    "courts, legal proceedings, arrests, investigations, accidents/criminal incidents, or "
    "law enforcement.\n"
    "Return relevance:\n"
    "  'true'    = clearly and primarily about police / crime / law.\n"
    "  'partial' = related but not primarily (mentions police/legal angle, or a crime is a "
    "side detail).\n"
    "  'false'   = not related at all.\n"
    "topic = a 1-3 word label (e.g. 'murder case', 'court verdict', 'sports'). "
    "reason = one short sentence."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "relevance": {"type": "string", "enum": ["true", "partial", "false"]},
        "topic": {"type": "string"},
        "reason": {"type": "string"},
    },
    "required": ["relevance", "topic", "reason"],
}

# ----- cleanup thresholds (ported from extract_articles.py) -----
EXTREME_WIDE, EXTREME_NARROW = 12.0, 0.08
MIN_AREA = 0.0002
WHITE_DROP = 0.90

# crop padding (ported from deploy_run.py): nudge edges out so tight seg boxes
# don't clip the first/last letters or the bottom line of an article.
PAD_LEFT = 0.006     # fraction of page width
PAD_RIGHT = 0.006
PAD_BOTTOM = 0.010   # fraction of page height
CROP_QUALITY = 95    # high-quality JPEG for saved crops


def junk_reason(bbox, crop, W, H):
    """Return a reason if this region is obviously not a readable article, else None."""
    x0, y0, x1, y1 = bbox
    w, h = x1 - x0, y1 - y0
    ar = w / max(h, 1)
    area = (w * h) / float(W * H)
    if ar > EXTREME_WIDE or ar < EXTREME_NARROW:
        return "junk shape"
    if area < MIN_AREA:
        return "too small"
    if crop.size:
        white_frac = float((crop.mean(axis=2) > 240).mean())
        if white_frac > WHITE_DROP:
            return f"mostly white {white_frac:.0%}"
    return None


def classify(crop_arr, model, session):
    """Send a crop to Gemini; return dict {relevance, topic, reason} (or an error stub)."""
    buf = io.BytesIO()
    Image.fromarray(crop_arr).save(buf, format="JPEG", quality=88)
    b64 = base64.b64encode(buf.getvalue()).decode()
    body = {
        "contents": [{"parts": [
            {"text": PROMPT},
            {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
        ]}],
        "generationConfig": {
            "temperature": 0,
            "responseMimeType": "application/json",
            "responseSchema": SCHEMA,
            "thinkingConfig": {"thinkingBudget": 0},  # classification needs no thinking
        },
    }
    url = ENDPOINT.format(model=model, key=API_KEY)
    for attempt in range(4):
        try:
            r = session.post(url, json=body, timeout=120)
            if r.status_code == 200:
                txt = r.json()["candidates"][0]["content"]["parts"][0]["text"]
                return json.loads(txt)
            if r.status_code in (429, 500, 503):
                continue  # transient -> retry
            return {"relevance": "false", "topic": "error", "reason": f"HTTP {r.status_code}: {r.text[:120]}"}
        except Exception as e:  # noqa: BLE001
            if attempt == 3:
                return {"relevance": "false", "topic": "error", "reason": str(e)[:120]}
    return {"relevance": "false", "topic": "error", "reason": "exhausted retries"}


def collect_inputs(target, maxside, tmpdir):
    """Return a list of page-image Paths. Renders any PDFs to tmpdir first."""
    import fitz
    files = [target] if target.is_file() else sorted(target.iterdir())
    pages = []
    for f in files:
        if f.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            pages.append(f)
        elif f.suffix.lower() == ".pdf":
            doc = fitz.open(f)
            for i, page in enumerate(doc, 1):
                rct = page.rect
                z = maxside / max(rct.width, rct.height)
                pix = page.get_pixmap(matrix=fitz.Matrix(z, z), alpha=False)
                im = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                op = Path(tmpdir) / f"{f.stem}_p{i:03d}.jpg"
                im.save(op, quality=CROP_QUALITY)  # crops are cut from this render
                pages.append(op)
            print(f"  rendered {len(doc)} pages from {f.name}")
    return pages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--seg", default="models/article_segmenter.pt")
    ap.add_argument("--block", default="models/block_detector.pt")
    ap.add_argument("--out", default="crime_articles")
    ap.add_argument("--maxside", type=int, default=3000)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-partial", action="store_true")
    ap.add_argument("--send-all", action="store_true")
    args = ap.parse_args()

    if not API_KEY:
        sys.exit("No Gemini API key. Set GEMINI_API_KEY env var, or put the key in a "
                 "'.gemini_key' file next to crime_filter.py.")

    from ultralytics import YOLO
    seg = YOLO(args.seg)
    block = YOLO(args.block)
    keep_levels = {"true"} if args.no_partial else {"true", "partial"}
    root = Path(args.out)
    session = requests.Session()

    grand = {"pages": [], "total_layouts": 0, "kept": 0}

    with tempfile.TemporaryDirectory() as tmp:
        pages = collect_inputs(Path(args.input), args.maxside, tmp)
        print(f"{len(pages)} page(s) to process\n")

        for img in pages:
            im = Image.open(img).convert("RGB")
            W, H = im.size
            arr = np.array(im)

            rs = seg.predict(str(img), conf=args.conf, imgsz=1280, verbose=False)[0]
            rb = block.predict(str(img), conf=0.25, imgsz=1280, verbose=False)[0]
            bn = block.names
            blocks = [(bn[int(c)], (b[0]+b[2])/2, (b[1]+b[3])/2)
                      for b, c in zip(rb.boxes.xyxy.tolist(), rb.boxes.cls.tolist())]

            # build the candidate list for this page
            cands = []
            if rs.masks is not None:
                for i, boxt in enumerate(rs.boxes.xyxy.tolist(), 1):
                    x0, y0, x1, y1 = (int(v) for v in boxt)
                    # padded crop: spread left/right/bottom so we don't clip edge text
                    px0 = max(0, x0 - int(PAD_LEFT * W))
                    px1 = min(W, x1 + int(PAD_RIGHT * W))
                    py1 = min(H, y1 + int(PAD_BOTTOM * H))
                    crop = arr[y0:py1, px0:px1]
                    inside = [c for (c, cx, cy) in blocks if x0 <= cx <= x1 and y0 <= cy <= y1]
                    cands.append({
                        "id": i, "bbox": [x0, y0, x1, y1],
                        "block_labels": inside,
                        "junk": junk_reason((x0, y0, x1, y1), crop, W, H),
                        "_crop": crop,
                    })

            # classify (in parallel) everything that isn't obvious junk
            to_send = [c for c in cands if (args.send_all or c["junk"] is None) and c["_crop"].size]
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                results = list(ex.map(lambda c: classify(c["_crop"], args.model, session), to_send))
            for c, res in zip(to_send, results):
                c["gemini"] = res

            # assemble outputs
            d = root / img.stem
            d.mkdir(parents=True, exist_ok=True)
            overview = im.copy()
            draw = ImageDraw.Draw(overview)
            page_rec = {"page": img.stem, "width": W, "height": H, "layouts": []}
            kept = 0

            for c in cands:
                x0, y0, x1, y1 = c["bbox"]
                g = c.get("gemini")
                rel = g["relevance"] if g else "skipped"
                rec = {
                    "id": c["id"], "bbox": c["bbox"], "relevance": rel,
                    "topic": (g or {}).get("topic", ""),
                    "reason": c["junk"] or (g or {}).get("reason", ""),
                }
                if rel in keep_levels:
                    kept += 1
                    fn = f"article_{c['id']:02d}_{rel}.jpg"
                    Image.fromarray(c["_crop"]).save(d / fn, quality=CROP_QUALITY)
                    rec["crop"] = fn
                    color = "lime" if rel == "true" else "yellow"
                    draw.rectangle((x0, y0, x1, y1), outline=color, width=5)
                    draw.text((x0 + 4, y0 + 4), f"{c['id']} {rec['topic']}", fill=color)
                else:
                    draw.rectangle((x0, y0, x1, y1), outline="red", width=2)
                page_rec["layouts"].append(rec)

            (d / "page.json").write_text(json.dumps(page_rec, indent=2, ensure_ascii=False), encoding="utf-8")
            overview.save(d / "_overview.jpg", quality=85)
            grand["pages"].append({"page": img.stem, "layouts": len(cands), "kept": kept})
            grand["total_layouts"] += len(cands)
            grand["kept"] += kept
            print(f"{img.name}: {len(cands)} layouts -> kept {kept} crime/law -> {d}")

    root.mkdir(parents=True, exist_ok=True)
    (root / "summary.json").write_text(json.dumps(grand, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE: {grand['kept']} crime/law crops kept across {grand['total_layouts']} layouts -> {root}/")


if __name__ == "__main__":
    main()
