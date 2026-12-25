# The next five steps

25 December 2026. The steps come from `ENHANCEMENT_PLAN.md` and were checked against today's code. **All five steps were built on 25 December; `CHANGELOG.md` has the results.** The text below is the plan as it was before.

| Step | What we do | Today | Afterwards |
|---|---|---|---|
| 0.1 | Save the finished work in Git | about 190 changed or new files, not saved | saved on a new branch |
| 2.1 | Repair the DMAS algorithms | DMAS finds 23 of 60 targets | 51 of 60 * |
| 2.4 | No blank or wrong picture without a word | two methods fail silently | a warning with the reason |
| 2.6 | Fix seven small faults | see the list below | fixed, one test each |
| 5.1 | A better standard picture for Quick Image | brightest spot right in 78 % of scans; few paths with drift: 37 % | 86 %; few paths with drift: 57 % * |

\* Tried today with test scripts on simulated scans; the app itself is unchanged. Real measurements can behave differently.

Order: 0.1 first, 5.1 last. The three in between do not depend on each other. All five together should take Claude about an hour, judging by today (nine tasks in 54 minutes). Step 2.4 is the hardest to predict.

After every step: its tests, a comparison with the benchmark that also lists what got worse, and a line in `CHANGELOG.md`.

---

## 0.1 Save the finished work

**Why.** Everything built so far exists only in this folder. If something breaks, there is no way back to today's state.

**What we do**
1. Run all tests once more. After the last full run two small fixes followed, and only the affected tests ran again.
2. Create the branch `enhance/phase-1` and save everything there in one commit. `main` stays as it is until you decide to take the work over.

Nothing is uploaded to GitHub unless you ask for it.

**You decide what stays out.** Suggestion: leave out these three.
- `Test_data/`: your measured scans (24 files, 5 MB). They would go to GitHub with the next upload. The tests that use them are skipped when they are missing.
- `md files/FIX_TWO_FAILING_TESTS.md`: both tests are repaired, so the note is out of date.
- Three pictures in `docs/screenshots/`: the tests overwrite them on every run.

**Done when** all tests pass and Git shows no other open changes.

## 2.1 Repair the DMAS algorithms

Four algorithms are affected: DMAS, F-DMAS, DS-DMAS and MICF-DMAS.

**What is wrong.** A radar signal has a strength and a phase. These four read only the real part and lose the rest. So the picture depends on a phase that says nothing about the object. Even on clean scans the brightest spot can be 63 mm away from the target.

**What we do**
- DMAS and F-DMAS use the full signal by default. The setting exists already, but it is switched off.
- DS-DMAS gets the same setting.
- MICF-DMAS no longer depends on the phase or on the order of the files.
- The old way stays available in the settings.

**Tried today**

| | Targets found, before | after | Largest error, before | after |
|---|---|---|---|---|
| DMAS | 23 of 60 | 51 of 60 | 63 mm | 1.4 mm |
| F-DMAS | 23 of 60 | 52 of 60 | 63 mm | 1.4 mm |

The error was measured on clean scans at 12 signal phases. This brings both level with DAS (51 of 60), not above it. DS-DMAS and MICF-DMAS are not tried yet.

**You will notice** that new DMAS pictures look different from old ones.

**Done when** all four are at most 2 mm off at all 12 phases, and their five entries are gone from the list of known faults in `tests/test_image_invariance.py`.

## 2.4 No blank or wrong picture without a word

**What is wrong**, seen again today on simulated scans:
- Level Set gave a completely blank picture for one of two clean scans.
- MR-GNI was 49 to 80 mm off in three of three scans where the empty scan had drifted.
- Neither said that something was wrong.

**What we do**
- One check for every algorithm. If a picture is blank, or bright only at its edge, a sentence says so and gives the reason. Invalid numbers are caught already.
- Level Set: find out why it starts from nothing, and repair the starting point.
- MR-GNI: start with the lowest frequency, and warn when the result does not explain the measured data.

**Not certain:** whether both methods can be repaired completely. If not, they will at least warn.

**Done when** no algorithm gives a blank picture without a reason on the 12 kinds of test scans, and the scans above show either the target or a warning.

## 2.6 Seven small faults

The last two were found today and are not in the plan.

| Today | Afterwards |
|---|---|
| A parameter sweep names a "best" setting even if none worked, and one failing setting stops the whole sweep | Failed settings are skipped; no "best" when none is valid |
| On a ring of 80 mm radius the picture ends at 54 mm. A target at 62 mm was shown 16.7 mm off | It reaches 72 mm (90 % of the radius), with a warning when the brightest spot touches the edge |
| DAS with "hann" weighting uses only one of three paths | Below 8 paths this weighting is ignored, with a note |
| The exported "conductivity" is not in S/m | It is converted to S/m |
| The Validation page can show the wrong channel when not all antenna pairs were measured, and it counts from 0 | It finds the channel by its antenna pair and counts from 1 |
| Where the target position is unknown, as in every measured scan, a sweep compares by "SCR". That number hardly depends on the setting (4.2 dB for all three DAS weightings in a test), so the "best" is chance | It compares by "peak over background", once a test shows that this number does react to the setting. It also replaces SCR in the comparison, the report and the exports |
| The "Bayesian" sweep stops with an error when a setting is a word, such as "uniform" | It works, or says before the start that it needs numbers |

**You will notice** larger pictures of the object. They have up to 1.8 times as many pixels, so slow methods take longer.

**Done when** each of the seven has a test that fails today and passes afterwards.

## 5.1 A better standard picture

**What is wrong.** Quick Image uses DAS, the simplest method. In strongly absorbing material its brightest spot is wrong in more than half of the scans. With 3 paths and strong drift it is wrong in 8 of 10.

**What we do**
1. Build the new algorithm `robust_image` as planned: back-projection (BPA) with all antenna paths at the same strength, where each point also counts by how well the paths agree there.
2. Quick Image then chooses by the number of paths: up to 7 paths `robust_image`, above that BPA, which is already in the app. Your own scans have 3 paths.

**Tried today:** share of simulated scans whose brightest spot is within 10 mm of the target.

| | DAS (today) | BPA | `robust_image` |
|---|---|---|---|
| Nine kinds of scan, mostly 28 paths (900 scans) | 78 % | **86 %** | 84 % |
| of these: strongly absorbing material | 45 % | **88 %** | 71 % |
| of these: εr 30 % wrong | 100 % | **100 %** | 93 % |
| Few paths with drift (600 scans) | 37 % | 48 % | **57 %** |
| of these: 3 paths with strong drift | 19 % | 25 % | **45 %** |

- **Neither method is best everywhere.** That is why the number of paths decides. The plan has `robust_image` alone.
- **The rule still has to be tested.** It was made after seeing these results. Not tried yet: 15 paths, and few paths in absorbing material. The final check needs fresh scans: seeds from 4000, because 0–59, 1000–1059, 2000–2099 and 3000–3149 are used.
- **Six other mixtures were tried.** The most promising one was no better than BPA with many paths and weaker than `robust_image` with few.
- **The plan's limit is missed once.** It says: nowhere more than 3 points worse than DAS. Without an empty scan BPA is right in 8 of 100 scans, DAS in 13. Neither is usable there, so we suggest not counting this kind. Always measure the empty scan too.
- **More paths help more than any algorithm.** With similar drift, 28 paths give 99 %, 3 paths 45 %.

**Suggestion:** Quick Image switches in this step. In the plan that happens only in 6.1, and until then you would not see the improvement.

**Done when**, on fresh scans, Quick Image is clearly better than DAS wherever there is drift, and nowhere more than 3 points worse where an empty scan was measured.

---

## What we need from you

1. **0.1:** may the work be saved in one commit, without the three things listed there?
2. **5.1:** may Quick Image switch from DAS to `robust_image` (up to 7 paths) and BPA (more paths)?
3. A look at the window on your screen. So far it was only tested off screen.

## Not in these steps

| Topic | Task in the plan |
|---|---|
| Larger picture in the window (today about 4 % of it) | 9.1 |
| Grade with colour and ring, for every algorithm | 9.3 |
| Search for εr, and subtraction that copes with drift | 5.2, 5.3 |
| A second, weaker target (DAS, BPA and CLEAN miss it today) | 4.2 |
| MVDR, Robust Capon and EIBMV depend on the order of the files | 2.2 |
| Rytov, TV and the scale of εr maps | 2.3, 2.5 |
