"""Post-training.

Stage 1's chat template and masks (`data`), the supervised fine-tuning run on a frozen table
(`run`, entered through `sft`), greedy samples for the format check (`sample`), the cached
decoder (`decode`), `bake chat` (`chat`) and the blend of a fine-tune with its base (`blend`).

`post` sits above `train` and below `cli`; nothing else in `akeratos/` imports it.
"""
