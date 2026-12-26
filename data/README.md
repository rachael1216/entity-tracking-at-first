# Reading the data

The JSON lines in [records](records/) contain model scores or free generations. Each file name gives a model, a design and an answer format. Rows use a frame number `i`, a variant `l` and a question index `k`. Use the three fields together to pair questions. Ordering of rows has no significance.

The [two-move release](../analysis/roles26/README.md) stores its generated passages, model output archives, interventions and analysis scripts together. Start with [cases39.csv](../analysis/roles26/cases39.csv).

## Models

| Key | Checkpoint | Precision |
| --- | --- | --- |
| base | google/flan-t5-base | FP32 |
| large | google/flan-t5-large | BF16 |
| q15bf | Qwen/Qwen2.5-1.5B-Instruct | BF16 |
| bf7 | Qwen/Qwen2.5-7B-Instruct, original comparison | BF16 |
| q7 | Qwen/Qwen2.5-7B-Instruct, extension | FP16 |
| mis | mistralai/Mistral-7B-Instruct-v0.3 | FP16 |
| tulu | allenai/Llama-3.1-Tulu-3-8B | FP16 |
| glm | zai-org/GLM-4-9B-0414 | BF16 |

GLM-4 uses the [same 512 pairs and 32 order-test texts](glm_texts.json). In [the score file](records/glm.jsonl), A denotes the two time questions and K the four component questions. The [run record](glm_run.json) gives the answer order and checkpoint hashes. In [the order results](../results/glm_summary.json), p and t mean the first and final room. The other rooms a and b keep their original identities after the exchange. The [role split](../results/glm_roles.json) is exploratory.

Tülu's targeted order retest and 24 three-object stories in the reader comparison use FP32. The latter file also includes five checks against the two-object FP16 run. They do not enter the 48-story denominator.

## Designs

[frames.json](frames.json) gives the underlying assignments. [rooms.json](rooms.json) contains the one-object and two-object texts. [stim.py](../analysis/stim.py) constructs the three-object stories and the two-move extensions. In the `pair`, `triple` and `twice` designs, C denotes local pairings, L denotes parallel lists, and the following two digits index the target position and the color rotation. In `single`, U and V differ in the original placement. The files with `other`, `otheralt` and `selfalt` complete the cross of the mover with the destination. The `order` and `foil` records correspond to [move order](../analysis/moves.py) and [other objects](../analysis/foil.py).

A ranks rooms without choices, B displays choices, C generates a response and D requests explicit placement records. E and F use alternative time expressions. K probes the initial box, final box and their two rooms, in that order. For direct questions, indices 0 and 1 ask about the initial and final state. Room scores follow study, hall, kitchen, bedroom. Color scores follow blue, red, green, black.

The N records test order of mention. [drop.json](drop.json) gives identifiers, offsets, source digests and values from [DROP](https://aclanthology.org/N19-1246/), distributed by [the dataset authors](https://huggingface.co/datasets/ucinlp/drop). U uses the original paragraph and V exchanges the first two values. The full Wikipedia passages are omitted.

## Pairing and interpretation

J means both answers are correct. R means the destination is given twice. O means a different initial error with the correct final answer. W means the final answer is wrong. `JR` counts rewrites from J to R, and `RJ` the reverse. Eligibility requires all four probes in both versions. The summary contains local and list counts in that order. The extension resamples complete frames 10,000 times with seed 220648. The original two-object estimates use a different draw for some reported intervals.

[order](order/) holds the separate sentence-exchange experiment. Eight stories were selected on earlier model responses. A further 90 frames were chosen by textual structure. In [the results](../results/contrasts.csv), p is the initial room, t the destination, a the first rival in the original and b the other rival. The two letters give answers before and after the exchange. First and second are relative to the original order.

[reader_sample.json](reader_sample.json) identifies the 48 stories. The key indexes the design, frame and variant. [Aggregate human counts](../appendix/reader_counts.csv) and [agreement](agreement.json) contain no individual response records. Within each pair of readers, agreement excludes responses without a unique room.

[Joint score frequencies](frequencies.json) group stories by condition, the model's joint success (0 or 1), the number of readers who got both questions right (0 to 3), and whether all four respondents named rooms on both questions (0 or 1). The last field gives the number of stories with those scores. [Paired gaps](../results/paired.json) use 10,000 draws of 12 stories per condition, with the readers fixed. The resulting intervals refer to variation across stories.

[GLM free responses](glm_answers.jsonl) come from a separate FP16 run on the same 48 stories. The user prompt asked for only the exact room name. The counts for box_old and box_new refer to box names given instead of rooms on initial and final questions. The corresponding correct_box counts require the color to match the object at that time. A box response earns no credit for the room. Decoding was greedy with a 16-token limit. [Placement records](../results/placement_lines.json) check whether the response gives both placements correctly on the first two lines and names only a room on the third. Each question in these two studies uses its own context.

### Answer heading and record order

[Fields](fields/README.md) describes the paired heading and order interventions, with separate initial and final questions. These comparisons are outside the original 69 batches.
