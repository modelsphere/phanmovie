# Reference media for smoke tests

Place your own multi-subject reference (MSR) inputs in this directory. Keep these media files out of Git.

- `image1.png`
- `image2.png`
- `image3.png`
- `audio1.mp3`
- `audio2.mp3`

The script submits all three images as subject references in numeric order. It pairs the first two images with their corresponding audio clips. The third image remains a subject reference. Use `--msr-prompt` to describe your own inputs.

Run both smoke tests from the repository root against a running service with both workflows available.

```bash
python scripts/smoke_v3.py --url http://127.0.0.1:8000
```

Use `--case t2v` or `--case msr` to run a single test. With the default single-host Compose deployment, use `--url http://127.0.0.1:8080 --case t2v`.

Videos default to `outputs/api_v3_smoke/`. Default paths are relative to the repository. The script resolves relative `--references-dir` and `--output-dir` overrides from your current working directory.
