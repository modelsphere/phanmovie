Place your own MSR test inputs here (these media files are not committed):

- image1.png
- image2.png
- image3.png
- audio1.mp3
- audio2.mp3

All three images are sent as subject reference images, in numeric order.
Audio1 pairs with image1; audio2 pairs with image2. Image3 is not implicitly
classified as a background. Override --msr-prompt to match your actual inputs.

Run both tests against an already running app.server:

    python scripts/smoke_v3.py --url http://127.0.0.1:8000

Use --case t2v or --case msr for a single test. Videos default to
outputs/api_v3_smoke/. Relative --references-dir/--output-dir overrides are
relative to your shell's current working directory; default paths are relative
to the repository, so the script can be launched from any directory.
