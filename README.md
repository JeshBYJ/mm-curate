# mm-curate

| | |
|---|---|
| **What** | A streaming curation pipeline for multimodal instruction data |
| **Why** | Raw VL instruction datasets are ~30% noise, dupes, or off-license samples |
| **Status** | 🟡 Experimental. Tested on LLaVA-Mix-665k + ShareGPT-4V-102k scale |
| **Stack** | Python 3.9+, PyTorch, open_clip, imagehash, NudeNet |
| **License** | MIT |

## TL;DR

```bash
pip install mm-curate
mmcurate run --config configs/default.yaml \
             --input  raw/llava_mix.jsonl \
             --output clean/llava_mix.jsonl
```

## Why this exists

If you're training (or fine-tuning) a VLM on scraped instruction data,
the bottleneck is rarely the loss curve — it's the junk in your inputs.
Typical batches from popular multimodal mixes contain 10–30% of:

- exact or near-exact image dupes
- the same prompt repeated with three slightly different GPT rewrites
- stock photos with licensing you actively don't want in training
- "captions" with confident assertions not supported by the image
- NSFW slipped in from scraped alt-text

`mm-curate` chains small, single-purpose filters over a streaming JSONL
manifest and writes out a cleaned version plus a rejection report. No
distributed training infra, no S3 adapters, no orchestration — just a
script you can actually read.

## Install

```bash
# core (dedup only):
pip install mm-curate

# with all optional filters:
pip install "mm-curate[clip,nsfw]"

# from source:
git clone https://github.com/JeshBYJ/mm-curate
cd mm-curate
pip install -e ".[dev]"
```

## Built-in filters

| Name                   | Purpose                                              |
|------------------------|------------------------------------------------------|
| `image_dedup`          | pHash near-dedup across images (multi-image aware)   |
| `text_dedup`           | Simhash + bucketing for conversation text            |
| `clip_quality`         | Min image-text CLIP similarity                       |
| `license_check`        | Deny-list of commercial stock URLs                   |
| `nsfw`                 | NudeNet pre-filter                                   |
| `hallucination_guard`  | Lexicon + answer-length heuristic                    |

List them at runtime with `mmcurate filters`.

## Config format

A config file is a list of filters in order. Each row flows through
left-to-right; the first filter to reject wins:

```yaml
filters:
  - name: image_dedup
    args: { hamming_threshold: 4 }
  - name: text_dedup
    args: { hamming_threshold: 3 }
  - name: clip_quality
    args: { threshold: 0.20 }
```

Two recipes ship out of the box: `configs/default.yaml` (balanced) and
`configs/strict.yaml` (aggressive — adds license + hallucination guards,
bigger CLIP backbone). Start with default, inspect the dropped samples,
then pick one.

## Writing your own filter

A filter is any object with `__call__(row) -> bool` and a `.stats` dict.
Register it and it becomes available by name in configs:

```python
from mmcurate.filters.base import register

@register("min_resolution")
class MinResolution:
    def __init__(self, min_px: int = 256):
        self.min_px = min_px
        self._dropped = 0

    def __call__(self, row):
        from PIL import Image
        if not row.get("images"):
            return True
        with Image.open(row["images"][0]) as im:
            w, h = im.size
        if min(w, h) < self.min_px:
            self._dropped += 1
            return False
        return True

    @property
    def stats(self):
        return {"dropped": self._dropped}
```

More in `docs/writing_a_filter.md`.

## Throughput

Rough numbers on a single box (12-core, RTX 3090, local NVMe):

| Filter           | Rows / sec  |
|------------------|-------------|
| `image_dedup`    | ~3,500      |
| `text_dedup`     | ~40,000     |
| `clip_quality`   | ~80 (B/32) / ~25 (L/14) |
| `license_check`  | ~200,000    |

The CLIP filter is the obvious bottleneck. Put it last.

## What I've run this on

| Dataset                  | In     | Out    | Retention | Time (1x 3090) |
|--------------------------|--------|--------|-----------|----------------|
| LLaVA-Mix-665k           | 665k   | 501k   | 75.3%     | ~38 min        |
| ShareGPT4V-102k          | 102k   | 87k    | 85.2%     | ~6 min         |
| M3IT-sampled-2M          | 2.04M  | 1.31M  | 64.2%     | ~2.1 hours     |

(With `configs/default.yaml`. Your mileage will vary — these are the
numbers I saw on my own runs; re-check when you run it on your data.)

## Caveats

- `hallucination_guard` is a heuristic. On some datasets it has a 10-15%
  false-positive rate. Audit rejections before trusting the cleaned set.
- `license_check` is a cheap URL-pattern check, not a legal review.
- Checkpointing works for JSONL output; Parquet resume is a TODO.

## License

MIT. See [LICENSE](LICENSE).
