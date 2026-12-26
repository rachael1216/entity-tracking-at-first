# Before either move

Use [cases39.csv](cases39.csv) for the fixed sample and the three *patterns.csv files for all 512 openings. The original screening involved one model, FLAN-T5-large, and 21 frames. No new outcome changed membership. In the independent one-move task 25 of these 39 openings passed the eight prerequisite questions and five belonged to the 86 rewrites with a change from both correct to destination twice.

## Replay without a GPU

Run from this directory with Python 3.12 and NumPy 1.26.4 in the repository. The top-level replay script also runs these steps. Input files are checked against [manifest.json](manifest.json) and the weight hashes in [weights.json](weights.json).

~~~sh
python -B build.py
python -B analyze.py
python -B crossed.py
python -B resolver.py
python -B audit.py
python -B cases.py
python -B paired.py
python -B overview.py
~~~

## Reading one row

The five digits in an opening are the zero-padded frame, object order and colour order. Read them as strings. For 00901 the ring starts in the study. In story 0 it moves to the bedroom, then the hall. Story 1 exchanges those two stops. The question always concerns the ring.

- In [stories.json](stories.json), a key such as 00901Lxx0 adds the construction (L for lists, C for local pairs), movers (x for the target, y for its companion) and order of goals. Each value holds the passage, three questions, starting room, two goal rooms, companion's starting room and correct final room. Indices 0 through 3 denote study, hall, kitchen and bedroom. The last character of a score key selects the question, 0 for at first, 1 for at the end, 2 for before either move or c for the initial question with the two moves omitted.
- In the patterns, positions are xx, xy and yx. P denotes the opening room, B the companion's original room, 1 and 2 the respective goals. A dot means the two permutations disagree on the role. A complete match requires 112 for both opening questions and 212 for the final question. This is a pattern of wrong initial answers.
- In cases39 the archive triples mean at first, before either move and at the end, on xx only. The two-letter direct and patched answers are before and end. The free and lookup pairs are at first and end. X marks an invalid response. The columns starting with C or L and the fields eight and one_move_86 concern the earlier one-move task alone.
- The patch donors self, time, local and swap denote the identical prompt, opposite question, local assignment, and local assignment with the two original colours reversed. In interchange, letters name answers relative to the recipient. In probe and quartets the crossed margin averages four wordings, once per frame and goal order. Repeated copies in the probe file are for joining with individual predictions.
- The measures give a point estimate followed by endpoints of a paired percentile interval, except for null summaries, which give the lower percentile, median and upper percentile across the 100 training-label permutations. Scores in different models have different scales. The supplementary paired.csv counts the two orders on xx separately from the eighteen-item criterion. It is a descriptive decomposition after inspection of FLAN and Qwen answers. The 32 comparison frames exclude every frame in the original selection.
- [PLAN.md](PLAN.md) preceded inference. The additional full-frame difference in [CROSS.md](CROSS.md) and the box lookup in [resolver.py](resolver.py) followed inspection of FLAN scores and outputs. The application returns the stated room for a bare colour plus the word box. It never changes the original free-response measure. The two shorter inputs are shared by the two possible goal orders for each construction.

## Model runs

The raw compressed JSON files under out/ contain four-room logits, intervention logits, real and shuffled probe scores and generated strings. Every file also gives the device, precision, library versions, checkpoint hashes and the hashes of the input materials. They do not contain the weights. Analysis needs no remote access.

To obtain fresh inferences, copy this directory to a clean working directory **without** the out/ folder, leave the input files intact, and run `python -u start.py` with CUDA, torch, transformers, accelerate, safetensors, sentencepiece and huggingface_hub. This downloads the three checkpoints into that directory and needs about 34 GB of storage. Replaying the statistics above does not download them. The reference run used torch 2.14.1+cu130 and transformers 5.24.1 on a T4, with BF16 FLAN and FP16 decoder-only models. Candidate ties use the first room in the stored order. Numerical equivalence across devices is not assumed. To avoid overwriting the released scores, do not run inference in this checkout.
