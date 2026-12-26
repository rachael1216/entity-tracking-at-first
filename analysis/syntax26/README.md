# Which visit does a question favour?

Each of 512 openings has two destinations for the same object. We change their assignment to the earlier and later events, and independently change their order in the printed text. Within each opening the departures and goals are fixed across three ways of specifying event order. The clock text also supplies an initial time and separates the clauses into sentences.

| Form | X happens first | Y happens first |
|---|---|---|
| C | 9 X. 11 Y. | 11 X. 9 Y. |
| K | X before Y | X after Y |
| F | After X, Y | Before X, Y |

X always appears before Y. The two moves are taken to have occurred. Thus moving the temporal clause and changing the word together preserve the room history, while either change alone reverses it. The word-by-position interaction and event order coincide by construction.

## Replay from this directory

Use Python 3.12 and NumPy. Keep the adjacent chron26 directory in place.

~~~sh
python3 -B build.py
python3 -B analyze.py
python3 -B shared.py
python3 -B verify.py
~~~

The builder checks the earlier stimuli and verifies the new input byte for byte. The analysis writes paired.csv and summary.json. The supplementary shared.json compares actual winners on the same passages across models. Here B counts earlier-goal errors on the initial question. I and E count correct responses. In paired differences, the second named model is compared with the first. These cross-model counts and the descriptive field in summary.json were examined after the main comparison. The independent check reconstructs the room map and the chronology from each text and recounts the published results from the scores. The follow-up plan and scoring scripts are recorded in lock.json. The original observation in FLAN was exploratory. The later word and position comparisons use all openings and the earlier set of 39 is marked separately.

## Data dictionary

* items.json contains 6,144 passages. The first five digits of each key denote a frame (three digits) and one of four variants (two digits). The letter gives the form. The last two bits swap destination order in time and in print respectively. The four indices are the starting room, earlier goal, later goal and companion's room. Room indices start at zero.
* Each passage has questions B (before either move), I (between the two moves), E (at the end) and P (prior to either move). These letters also end each score key. Scores are logits of the four single-token room names in the order study, hall, kitchen, bedroom. Only those four choices enter the rankings. In ties the first room in this list wins.
* The new result files hold 24,576 four-way rankings per decoder model and 12,288 for FLAN. The other 12,288 FLAN rankings are the unmasked first four entries under scores[key][0] in ../chron26/out/{K,C}.json.gz. Technical duplicates are under audit and never increase a denominator.
* In paired.csv each row is an opening in one model. The suffixes fwd and rev give the mean advantage of the earlier goal over the later goal across two assignments. The four characters of choices follow 00, 11, 01, 10. Here B, I, E and H stand for the starting room, the two goals in time order and the companion's room. The IE count ranges from zero to two correct pairs on the reverse passages.
* A flip requires a strictly positive reversed margin on B (or P) and a strictly negative one on I. The starting room can still win. The field always requires four actual earlier-goal answers on B (or P) and four first-mentioned goals on I. The unique count excludes joint patterns with any tied winning score. both_gt_0125 is a supplementary sensitivity check requiring both margins to clear 0.125 in their respective directions.
* In summary.json, cells gives the advantage of the first printed goal in the order K forward, K reverse, F forward, F reverse. The contrast coefficients are the means of these four cells weighted by ++++, +--+, ++-- and +-+- for first mention, connective, main clause and earlier event respectively. For a reverse passage this printed-order margin has the opposite sign from rev.
* In paired, KCB compares K minus C on B versus I. KPB compares P versus B in K, both against I. Gain and loss are opening counts with the pattern only on the left or right. Triples give the point estimate and 2.5th and 97.5th bootstrap percentiles. We resample the same 128 intact frames in 10,000 draws with NumPy seed 270126. Logit units are model specific.

## Inference

To rerun the new rankings, copy the files named by lock.json and the lock into an empty working directory with a CUDA device, PyTorch, Transformers, Accelerate, Hugging Face Hub, SentencePiece, safetensors and NumPy. Run python3 -B start.py. This downloads the original checkpoints and requires sufficient disk space. The hashes are checked against weights.json. The packed decoder evaluation hides every token outside a path's own prefix, restores its position IDs and compares 144 rows to direct evaluation before scoring. The exact winner counts and score differences are stored with the outputs. FLAN uses separate inputs and an archived reference check. The results record the device, precision by checkpoint, software versions and elapsed seconds. No reader data enter this comparison.
