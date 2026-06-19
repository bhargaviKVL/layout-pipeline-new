# Crime Article Filter

Segments newspaper pages, then keeps ONLY the articles about police / crime / law,
judged by Gemini (`gemini-2.5-flash`).

## Contents
- `crime_filter.py` — the pipeline
- `models/article_segmenter.pt` — YOLO-seg article grouping model
- `models/block_detector.pt` — YOLO block (Body/Title/Picture/Ad) model
- `run.bat` — convenience launcher (Windows)

## Run
Reuses the Python env from the `work` folder (has torch / ultralytics / fitz / requests):

```
"C:\Users\yesho\OneDrive\Desktop\work\venv_layoutparser\Scripts\python.exe" crime_filter.py <input> --out crime_articles
```

`<input>` can be an image, a folder of images, a PDF, or a folder of PDFs.
PDFs are auto-rendered at 3000px before segmentation.

Or just double-click `run.bat` and drag a file/folder onto it.

### Options
- `--out DIR`      output root (default: `crime_articles`)
- `--no-partial`   keep only `true` (skip `partial`)
- `--send-all`     also classify obvious-junk regions
- `--workers N`    parallel Gemini calls (default 8)
- `--maxside N`    PDF render long-edge px (default 3000)

## Output (per page, under `crime_articles/<page>/`)
- `article_NN_true.jpg` / `article_NN_partial.jpg` — the kept crime/law crops
- `page.json` — EVERY detected layout: id, bbox, block_labels, relevance, topic, reason
- `_overview.jpg` — green = true, yellow = partial, red = dropped

## API key
The Gemini API key is read from (in order):
1. the `GEMINI_API_KEY` environment variable, or
2. a `.gemini_key` file next to `crime_filter.py` (one line, the key).

`.gemini_key` is gitignored and never committed. Create it locally:
```
echo YOUR_KEY_HERE > .gemini_key
```
