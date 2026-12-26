# Which visit did the description put first?

This follow-up uses google/flan-t5-large and the 512 list openings of the two-move study. It preserves the selected 39 as a separate stratum. See PLAN.md for the contrasts fixed before inference and lock.json for the input and code digests. No reader responses enter.

From this directory run the following commands under Python 3.12 with NumPy installed.

```sh
python3 -B build.py
python3 -B audit.py
python3 -B verify.py
python3 -B checks.py
python3 -B contrast.py
```

build.py checks the prior archive, rebuilds the exact texts and confirms byte equality. audit.py replays the trial table and aggregate estimates from compressed model outputs. verify.py reads the sentence times or connective and independently checks the room key, predictions, margins and selective repair counts. checks.py counts unique winners, transitions and agreement between room and colour readouts. These last breakdowns, including the paired before versus between margin, were added during the analysis. contrast.py joins the two new wordings by opening. The repository's replay.py includes all five commands.

## Identifiers

Preserve five digits for an opening. The first three identify a frame, the last two specify object and colour order. The next character gives the form. R repeats the earlier Next / Later passages. C uses the times 8, 9 and 11 a.m. K joins the moves with before or after. The last two digits of a passage key reverse event order and mention order respectively, relative to the same two named destinations. Different digits signal conflict. The final character on a prompt key gives the question, B before either move, I between moves and E at the end.

In items.json the five entries are text, three questions, two character positions for the destination colours, four room indices in the order initial, intermediate, final, companion, and the colour at each of the four candidate rooms. The three .json.gz files give an array per prompt. The five rows are unmasked, late mask on the first and second mentions, then the corresponding full masks. Columns 1 to 4 give logits in the room order study, hall, kitchen, bedroom. The remaining columns give colour logits in the corresponding room order. The same tie rule applies to both. The auxiliary colour readout uses the same forward pass as the room scores.

In trials.csv, a three-letter answer string is ordered by the questions B, I and E. P means the starting room, I the room between visits, E the final room and H the companion's room. PIE is exactly right. A score column is the earlier event destination logit less the later event destination logit. In summary.json a frequency vector uses P,I,E,H. Changes are gains then losses. A confidence interval array gives the paired estimate and the two percentile limits. The first mask always refers to the first move in the text, even when that move happened last. All unconditional intervals resample complete frames. Counts restricted to correct responses on other questions are descriptive.

## Repeating inference

Use a fresh directory with run.py, build.py, PLAN.md, lock.json and items.json. Run python3 -B run.py with PyTorch, Transformers, SentencePiece, Hugging Face Hub and a CUDA GPU. The released run used a Tesla T4 with bfloat16 weights, batch size 48 and the software and file hashes recorded in each result. The program downloads the public checkpoint unless T5_HOME points to a local copy. It checks the weight file and every target span. Each batch compares a sham restoration to untouched logits exactly. A late run restores the original hidden vector after decoder block 18. The encoder output remains fixed. A full mask operates only on decoder cross-attention, starting in block 1.

## Same-opening follow-up

The plan specified all three questions and both order contrasts. After the runs we also counted openings with opposite strict signs for the initial and intervening questions under reverse narration. The file contrasts.csv gives one row per formulation and opening, with b and i defined as the earlier visit margin over the later, averaged over the two assigned rooms. The B_event_I_text column requires b > 0 > i. The always column instead tests the four-way choices on all four versions, requiring the earlier visit on B and the first move mentioned on I. Neither score sign implies a four-way win. contrast.json includes the paired frame intervals, tracking of the same cases through the masks, and a separate repair count for answers that follow the earlier event, which comes second in reverse narratives. The 39 selected openings can be identified using the five-character keys in trials.csv.
