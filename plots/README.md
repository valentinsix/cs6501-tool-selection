# Project figures

Generated figures live in this directory. Rebuild them with:

```bash
python plots/scripts/make_plots.py
```

The script reads the committed JSON files under `results/`; it does not need a model, GPU, or
private dataset. SVG is the canonical output format. If ImageMagick is available, matching PNG
files are generated automatically.
