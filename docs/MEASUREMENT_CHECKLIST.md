# Measurement checklist: 8 antennas, gel phantom, metal object

Date: ____________  Operator: ____________

**The one rule:** from step 3 until the end, nothing moves except the cable ends you reconnect and the metal you insert.
On 3 Dec, two scans of the same empty beaker pair differed by 73 %, more than the metal changed some pairs.

## 1. Write down first

| What | Value |
|---|---|
| Ring radius: beaker centre to antenna (mm) | |
| Glass thickness (mm) and type | |
| Beaker inner diameter (mm) | |
| Gel height, and antenna height above the base (mm) | |
| Gel temperature (°C) | |
| Metal: shape, diameter, length (mm) | |
| Metal position from the centre: x, y (mm) | |
| Antenna type and direction (all the same way up) | |

- [ ] Number the antennas 1 to 8 **anticlockwise seen from above**, 45° apart. Antenna 1 is on the +x axis (0°), antenna 3 on +y.
- [ ] Mark x and y on the beaker rim, so the metal position uses the same axes.
- [ ] Photo from above with the antenna numbers visible.
- [ ] Measure the gel with the DAK over **0.5 to 6 GHz** at the same temperature. Export as text or CSV and save it as `gel_dak.csv`.

## 2. VNA settings

- [ ] 0.5 to 6 GHz, **1005 points**, the same averaging for every file.
- [ ] Let the VNA warm up, then calibrate at the **ends of the cables** that connect to the antennas.
- [ ] Don't recalibrate or change any setting until the session is finished.
- [ ] VNA port 1 is always Tx and port 2 always Rx.
- [ ] Put 50 Ω loads on the antennas not in use, if you have them.

## 3. Leakage test (2 files, folder `checks/leakage`)

On 3 Dec a strong signal arrived at about 4 ns on every path. These files help find out why.

- [ ] Both cable ends on 50 Ω loads: `loads_T1_R2.s2p`
- [ ] Antennas 1 and 5 connected, cables moved to another route: `cables_moved_T1_R5.s2p`. Put the cables back afterwards.

If the 4 ns signal is also in the loads file, it comes from the VNA or the cables. If it shifts when the cables move, it is the cables.

## 4. Reference scan: gel, no metal (28 files, folder `scan/reference`)

- [ ] Tape every cable down. Hold the connector, not the antenna, when you reconnect.
- [ ] Measure all pairs in the table below (column "Ref").

## 5. Repeat check, before the metal goes in (7 files, folder `checks/repeat`)

Measure these again without touching the beaker:

- [ ] `T1_R2.s2p`
- [ ] `T1_R3.s2p`
- [ ] `T1_R4.s2p`
- [ ] `T1_R5.s2p`
- [ ] `T1_R6.s2p`
- [ ] `T1_R7.s2p`
- [ ] `T1_R8.s2p`

**Stop or go.** In MWI Lab import `checks/repeat`. For "Reference scan", press *Folder...* and choose `scan/reference`.
Read "The signals differ from the reference by … %" on the Data page.
Ignore the red "Only 7 signal paths" line; it is expected here.

| Difference | Do this |
|---|---|
| Under 5 % | Go on |
| 5 to 15 % | Fix the loosest cable or antenna and repeat this step |
| Over 15 % | Stop. Fix the mounting and redo step 4 |

These limits are a rule of thumb. What matters is that the repeat difference is at least 3 times smaller than the metal difference in step 7.

Repeat difference: ______ %

## 6. Insert the metal

- [ ] Lower it straight down without pushing the beaker. Use a holder or a lid with a hole.
- [ ] Put it **off centre**, for example at x = 20 mm, y = 10 mm. A wrong setup is easier to spot there than at the centre.
- [ ] Start with **one** metal object. Three at once are much harder to check.
- [ ] Measure and write down its real position in step 1.

## 7. Metal scan (28 files, folder `scan/target`)

- [ ] Same pairs, same order, same names (column "Metal").

| # | Tx (port 1) | Rx (port 2) | File name | Ref | Metal |
|---|---|---|---|---|---|
| 1 | 1 | 2 | `T1_R2.s2p` | [ ] | [ ] |
| 2 | 1 | 3 | `T1_R3.s2p` | [ ] | [ ] |
| 3 | 1 | 4 | `T1_R4.s2p` | [ ] | [ ] |
| 4 | 1 | 5 | `T1_R5.s2p` | [ ] | [ ] |
| 5 | 1 | 6 | `T1_R6.s2p` | [ ] | [ ] |
| 6 | 1 | 7 | `T1_R7.s2p` | [ ] | [ ] |
| 7 | 1 | 8 | `T1_R8.s2p` | [ ] | [ ] |
| 8 | 2 | 3 | `T2_R3.s2p` | [ ] | [ ] |
| 9 | 2 | 4 | `T2_R4.s2p` | [ ] | [ ] |
| 10 | 2 | 5 | `T2_R5.s2p` | [ ] | [ ] |
| 11 | 2 | 6 | `T2_R6.s2p` | [ ] | [ ] |
| 12 | 2 | 7 | `T2_R7.s2p` | [ ] | [ ] |
| 13 | 2 | 8 | `T2_R8.s2p` | [ ] | [ ] |
| 14 | 3 | 4 | `T3_R4.s2p` | [ ] | [ ] |
| 15 | 3 | 5 | `T3_R5.s2p` | [ ] | [ ] |
| 16 | 3 | 6 | `T3_R6.s2p` | [ ] | [ ] |
| 17 | 3 | 7 | `T3_R7.s2p` | [ ] | [ ] |
| 18 | 3 | 8 | `T3_R8.s2p` | [ ] | [ ] |
| 19 | 4 | 5 | `T4_R5.s2p` | [ ] | [ ] |
| 20 | 4 | 6 | `T4_R6.s2p` | [ ] | [ ] |
| 21 | 4 | 7 | `T4_R7.s2p` | [ ] | [ ] |
| 22 | 4 | 8 | `T4_R8.s2p` | [ ] | [ ] |
| 23 | 5 | 6 | `T5_R6.s2p` | [ ] | [ ] |
| 24 | 5 | 7 | `T5_R7.s2p` | [ ] | [ ] |
| 25 | 5 | 8 | `T5_R8.s2p` | [ ] | [ ] |
| 26 | 6 | 7 | `T6_R7.s2p` | [ ] | [ ] |
| 27 | 6 | 8 | `T6_R8.s2p` | [ ] | [ ] |
| 28 | 7 | 8 | `T7_R8.s2p` | [ ] | [ ] |

Metal difference on the Data page (import the folder `scan`): ______ %

## 8. Before you take anything apart

- [ ] `scan/reference` and `scan/target` have 28 files each.
- [ ] Import `scan` in MWI Lab, choose *Ring* and enter your radius. The check should say **28 signal paths**.
- [ ] The metal difference is at least 3 times the repeat difference.
- [ ] Tissue & Physics, My Setup: enter the glass, load the DAK file, press **Compare to data**, then **Apply to data**.
- [ ] Subtract the reference, run DAS, and compare the spot with the metal position you wrote down.
- [ ] Move the bandwidth bar. A real object stays in about the same place.

If the spot is mirrored or rotated, check the antenna numbering direction and where antenna 1 is.

## Folders

```
2026-xx-xx session/
  gel_dak.csv
  scan/              <- import this folder
    reference/       28 files, gel only
    target/          28 files, gel with metal
  checks/
    leakage/         2 files
    repeat/          7 files
```

Keep the names exactly as written: the app reads the antenna numbers from `T1_R2`, and finds the reference from the folder name.
