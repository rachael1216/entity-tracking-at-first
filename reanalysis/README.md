# Following a room or following a stop

This directory accompanies Sections 5 and 6 of *Before Either Move*. The paired score analysis is retrospective. It reuses the ranking and state replacement outputs in analysis/roles26, together with data/original86.json. The original plan and sampling rules are in analysis/roles26/PLAN.md. The new analysis requires Python 3 and NumPy. No checkpoint or network access is needed.

Run from the root of the extracted data archive.

```sh
shasum -a 256 -c SHA256SUMS
python3 -B reanalysis/order.py
shasum -a 256 -c REANALYSIS_SHA256SUMS
```

The first manifest covers the released inputs. The second covers this revision. The program checks the input identifiers, hashes, the 512 openings and the signs in the archived answer patterns. The output order.json gives totals and percentile intervals from 10,000 draws over 128 complete frames. A single draw preserves the four order variants, both itineraries and the paired model or wording comparison. Percentage differences are in points. The three tags large, q7 and tulu denote FLAN-T5-large, Qwen2.5-7B-Instruct and Tülu 3 8B.

## Reading the records

* order_pairs.csv has 9,216 rows. Preserve leading zeroes in the five-character opening identifier. Each row combines the two orders of the same object's stops. L denotes parallel lists and C local pairs. Questions 2, 0 and 1 ask about the time before either move, at first and at the end. The sample flag marks the original 39. The one_move_86 flag marks a different set from the previous one-move study. The identifiers shared by the two groups of 86 appear under overlap.intersection in order.json.
* d_ab and d_ba both subtract the logit of room b from that of a. The rooms are identified by the visits in order 0. S is half the difference and M half the sum. A positive S favours whichever room is visited first. beats_last requires S > |M|. opening_margin is the smaller lead over both original rooms. first requires the first stop to win both four-way choices. strict_first excludes ties. end requires both final answers to be correct and both requires first and end. The answers column records the two replies in itinerary order. P and B mark the target's and companion's original rooms. 1 and 2 mark first and last stops. A tie goes to the earliest candidate in the order study, hall, kitchen, bedroom.
* on_reversal.csv starts from each passage in the selected sample which elicited first stop and correct final room. It follows the same model after reversing the itinerary. A row counts a source passage. An opening may provide two rows. See 04811 for the book and 08110 for the ball.
* donor_pairs.csv has 639 rows, one per checkpoint, intervention depth and opening. B and E are S under self replacement for the earlier and final questions. B_from_E and E_from_B cross the questions within each passage before recomputing S across itineraries. A flip requires B > 0 > E and B_from_E < 0 < E_from_B. It need not change a four-way answer. The 39 selected and 32 comparison openings are kept separate.

The original archive gives passage-level probes, exchanges and decoding controls. The reanalysis does not refit a probe, choose a new intervention site or change the sample.
