# Local evaluation data

If you already have a copy of the evaluation data, extract or copy its three directories into this layout from the repository root.

```text
dataset/
├── annotations/  # Core81 task and step annotations
├── images/       # Screenshots referenced by the annotations
└── subsets/      # Diagnostic subsets and scoring targets
```

To keep the data outside the repository, set `MCS_ANNOTATIONS_DIR`, `MCS_IMAGES_DIR`, and `MCS_SUBSETS_DIR` to the corresponding directories. Follow the terms included with your data copy and the evaluation commands in the [quick start](../README.md#quick-start).
