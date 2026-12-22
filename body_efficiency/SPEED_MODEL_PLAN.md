# Plan: what goes with ball speed (written 2026-12-22, before running `speed_model.py` on the real data)

**Why.** The earlier "efficient throwing / hitting" conclusions were withdrawn: "bat speed" was wrist speed, the R² steps
changed sample (40 → 27 people), the groups were split on the outcome, and the foot strike detection was inaccurate.

**Already seen before this plan** (so these are not blind): on 38 hitters measured bat speed vs exit velocity R² 0.63 (hand
speed computed from our markers 0.10), on all 98 hitters 0.70; the old features' cross-validated R² (pitching 0.54, hitting 0.28);
means and ranges of every variable. No relation between the new mechanics variables and ball speed has been looked at.

**Data.** Every pitch (411, 100 people) and swing (677, 98 people) of OBP, OBP's own measurements where they exist
(`build_speed_features.py`). One row per person = mean of their trials. All models of a comparison use the same people.

| | speed | mechanics (fixed list) |
|---|---|---|
| Pitching | peak wrist speed | stride, centre-of-mass speed, lead-leg force, lead-knee extension, pelvis and torso rotation speed, hip-shoulder separation, layback |
| Hitting | measured bat speed at contact | stride, centre-of-mass speed, lead-leg force, pelvis and torso rotation speed, hip-shoulder separation at foot plant |

**Questions**
- Q0 How repeatable is a person's ball speed (reliability of the mean)?
- Q1 How much of the difference between people does arm / bat speed alone explain, and how far apart are people with the same speed (residual SD)?
- Q2 Beyond arm / bat speed and body size, do the mechanics add anything?
- Q3 Without arm / bat speed (which mechanics may work through), do they?
- Q4 Which mechanics go with arm / bat speed itself?
- Q5 Inside the same person: on which trials is the ball faster?
- Q6 Hitters, inside the same person: bat speed, attack angle and impact position (linear, plus squares of the side and height), incoming pitch speed.

**Statistics.** Linear regression. Between people: 10-fold cross-validated R² (200 random splits; prediction of people not in the
fit), Freedman-Lane permutation test (10,000) for the whole block and for each variable, bootstrap 95 % CI (5,000), effects per
1 SD. Inside a person: person means removed, standard errors clustered by person. Holm correction within each question and sport.

**Decision rules**
- "The mechanics add something" only if the block p < 0.05 **and** cross-validated R² goes up.
- A single variable "goes with" ball speed only if its Holm p < 0.05. Otherwise: "not shown", with its CI; never "no effect".
- Q3 and Q4 are the main results if Q2 adds nothing (mechanics can act through speed).
- Sensitivity (reported, never used to replace the main result): age and playing level added (S1, S3), best trial instead of the mean (S2).
- Observational data from one lab: no causal wording, no advice.
- Run once. Any later change is listed below with the reason, and both results are kept.

## Changes after the first run
None.
