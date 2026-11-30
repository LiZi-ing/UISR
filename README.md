# UISR

## Introduction

Uncertainty-integrated symbolic regression (UISR), version 1.0.0, by Ziting Li.
UISR combines DM² uncertainty-guided three-objective Pareto screening with
fixed-structure refitting, Gaussian likelihood and BIC final selection. Native
GP, PSRN, Fitness and Feedback remain part of the search implementation.
This distribution provides UISR and its own validation/ablation interfaces;
independent comparison algorithms are not included.

## Installation

Use CPython 3.10 and a CUDA-capable NVIDIA GPU for search. The validated runtime
uses PyTorch 2.7.1+cu128 on RTX 5070. High-precision material DM² runs on CPU.
Direct dependency versions are declared in pyproject.toml; official artifact
URLs, SHA256 hashes and transitive dependencies are in configs/dependencies/.

```powershell
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install .
uisr synthetic --help
uisr material --help
```

For offline installation use SHA-verified locked wheels with PIP_NO_INDEX=1 and
PIP_FIND_LINKS pointing to the wheelhouse. Do not disable TLS verification.
Keep the extracted repository: paper datasets are repository resources, not
wheel data. Use --repository when running outside the repository root.

## Usage

### Configurable algorithm

```powershell
uisr run --config configs/user_config.json
```

Edit the one USER example, not Python source. Paths in `repository` are relative
to the config file; Train/Validation/Test/Query/output paths are relative to that
repository, or absolute. The supplied `repository: ".."` selects this repository
from configs/user_config.json. USER runs reuse an existing output directory and replace its previous UISR
result documents transactionally. Unrelated files are preserved; unrelated or
busy databases are not overwritten. Paper-profile commands still require a new
output directory. `uisr run --help` also lists paper-only CLI selectors.

The USER path calls the same ProductionUISRRegressor and native GP/PSRN as the
paper paths, with no new generator, Fitness, Feedback or model-selection math.
It is explicitly a new user configuration, not a claim to replay a paper task.
The existing generic posterior backend uses float64 GP/DM² and native float32
CUDA search; the paper 4.2 80/110-digit backend is retained without downgrade.
Only two input variables are supported by current production BIC. Map any four
distinct CSV columns to two inputs, a target and measured standard uncertainty.
Extra unmapped columns are ignored. Values must be finite; measured uncertainty
must be positive. It is never invented or replaced with GP posterior variance.

| Config field | Actual supported values / effect |
|---|---|
| profile | USER; the two paper configurations are also accepted by this entry |
| repository, output | Resource repository and output directory; USER results are replaced on rerun |
| data.train | Train CSV; used for GP, search and constant fitting |
| data.validation | Separate CSV or null; scored only after each Train/BIC lock |
| data.test | Separate CSV or null; not opened until the final model is locked |
| data.inputs | Exactly two distinct column names, mapped to x0,x1 |
| data.target, data.uncertainty | Distinct target and standard-uncertainty columns |
| data.normalization | none or train_median; medians come only from Train |
| seed | Integer 0 through 2**32-1; not restricted to paper seeds |
| search_seconds | Finite positive fit-entry budget; preparation/BIC timed separately |
| device | cuda only; unavailable CUDA fails explicitly |
| precision | posterior=float64, dm2=float64, psrn=float32; other USER precision combinations rejected |
| gp.kernel | RBF or MATERN32, using the existing actual kernel classes |
| gp.variance | Positive kernel variance amplitude |
| gp.length_scales | One positive shared scale or two positive ARD scales |
| gp.normalization | none or train_standard, fitted only on Train |
| gp.jitter | Finite nonnegative numerical GP jitter, distinct from DM² regularization |
| gp.query | train, or a finite two-input-column CSV; no Query target fitting; cannot be Test |
| gp_search.epoch | Positive native generator epoch count |
| gp_search.pops, tournsize | Positive population and tournament sizes |
| gp_search.max_height, max_const | Positive tree-height bound, nonnegative maximum constants |
| gp_search.cxpb, mutpb | Native crossover/mutation probabilities in [0,1] |
| gp_search.times, hof_size | Positive native evolution repetitions and hall-of-fame size |
| gp_search.token_discount | Native discount in [0,1], without a new reward definition |
| gp_search.reward_end_threshold | Finite nonnegative native GP termination threshold |
| gp_search.has_const, const_optimize | Native booleans for constants and existing GP constant optimization |
| psrn.operators | One of the two complete ordered vocabularies below; no silent substitution |
| psrn.layers | 3; other depths lack a verified public DR resource and are rejected |
| psrn.stages | Nonempty list of {slots:5 or 7, seconds:positive}; these are native stage maxima |
| psrn.top_k, chunk_size, n_down_sample | Positive integers passed to native Top-k, streaming chunks and row sampling |
| convergence.minimum, patience | Positive successful-Feedback-cycle limits; paper defaults remain 5/3 |
| lambda_rel | Finite nonnegative relative DM² regularization, lambda_abs=lambda_rel*trace(H Sigma H.T)/(M-1) |
| selection_protocol | Existing Selection B IDs: UISR_SELECTION_B_V1, UISR_SELECTION_B_SCALAR_FAMILY_V1, or their existing *_CANDIDATE compatibility IDs; no MSE fallback |

Verified ordered PSRN vocabularies are:
`[Add,Sub,Mul,Div,Pow2,Sqrt,Log,Exp]` and
`[Add,Mul,SemiSub,SemiDiv,Identity,Sin,Cos,Exp,Log]`.
Pow2 is square (the GP primitive is N2); general Pow is not enabled. The matching
GP vocabulary and exact SHA-verified 5/7-slot DR masks are selected together.
Only these combinations are supported; arbitrary subsets/reordering, slots and
network depths are rejected rather than reusing an incompatible mask. Operators
retain their existing backend semantics; the native and material profiles must
not be described as universally identical protected/unprotected functions.
No new mask enumeration or scientific pruning rule is introduced.

Kernel parameters in USER mode are explicit and fixed; the existing Train-only
GP equations compute a fresh latent posterior. USER does not silently run the
paper material hyperparameter optimizer or use a historical posterior. The
paper material route retains its original fitting/precision protocol.

The new output contains one results.sqlite3 with effective configuration, data/
Query/resource identities, native stage observations, complete-pool certificate,
BIC candidates, the unique expression/parameters, metrics and true stop state.
Read BIC_SELECTION.json / FINAL_EXPRESSIONS.csv / LOCKED_MODEL document keys using
SQLite, e.g. `SELECT payload FROM documents WHERE name='LOCKED_MODEL'`.
The raw expression uses x0,x1 after the saved Train reference transformation.
`uisr.selection.safe_ast_evaluator.evaluate_ast` can independently evaluate it
without fitting. Optional Test evaluation saves TEST_EVALUATION and never
changes the locked equation. Failed/no-model runs remain explicit, not successes.
USER_INTERRUPTED and FAILED are distinct from CONVERGED and BUDGET_EXHAUSTED.
The global budget is cooperative, not a hard kill: overrun is measured. Native
stage maxima can exhaust the schedule before the global cap; stop_detail and
actual elapsed times disclose this instead of claiming the global cap was used.
Generic cross-seed automatic structure equivalence or representative grouping
for arbitrary seed cohorts is not implemented. Existing reviewed paper-cohort
material-results/material-test tools below remain available.

### Paper configurations through the same entry

```powershell
uisr run --config configs/section_4_1/SYNTHETIC_PUBLIC.json --dataset F1_LINEAR --noise S002 --replicate R01 --seed 7 --mode P1 --output runs/f1
uisr run --config configs/section_4_2/MATERIAL_PUBLIC.json --data-index 0 --condition FULL --seed 7 --output runs/cr2o3
```

These call the existing synthetic/material wrappers and the same production
algorithm, retaining the exact paper parameters. Paper seed/condition restrictions
apply only to those explicitly selected paper profiles. Legacy synthetic/material
commands are retained for compatibility, not as separate scientific engines.

### Section 4.1 and ablations

F1: `0.20 + 0.05*x0 + 0.10*x1`; F2: `0.20 + 0.08*x0*x1`.
NEW_SYNTHETIC_V1 contains 30 Train points and 50 noiseless Test points per law;
noise sigma 0.002/0.005/0.010, repeats R01/R02/R03 and seeds 7/27/47/57/67/77.
The 18 frozen RBF posteriors, fixed 40-point Query and DR masks are hash-checked,
not regenerated. The parameterized public configuration is configs/section_4_1/SYNTHETIC_PUBLIC.json; data/GP bindings remain in that section's manifests directory.

```powershell
uisr synthetic --repository . --dataset F1_LINEAR --mode P1 --output runs/f1
uisr synthetic --repository . --dataset F2_INTERACTION --mode P1 --output runs/f2
uisr synthetic --repository . --dataset F1_LINEAR --mode P0 --output runs/f1-p0
uisr synthetic --repository . --dataset F1_LINEAR --validate-only --output runs/check
```

Default budget is the frozen180 seconds from fit entry. For an explicitly marked
SMOKE_TEST, add --smoke-seconds 45. P0 uses two objectives and P1 uses
MSE/complexity/DM虏; both use the same production fitter/selector. Each eligible run
saves Minimum MSE and BIC selections from **the same scored fits and same pool**.
No second search/refit is performed for selection ablation. BIC keeps the
production `(BIC, original_ast, candidate_id)` tie order.

### Section 4.2 and user data

Run from the repository root into new output directories. These are real
900-second searches, not reporting commands; they were not executed for this
metadata update.

```powershell
uisr material --repository . --train data/experimental/Cr2O3/train.csv --validation data/experimental/Cr2O3/validation.csv --data-index 0 --condition FULL --seed 7 --output runs/cr2o3-full-s7
uisr material --repository . --train data/experimental/PU/train.csv --validation data/experimental/PU/validation.csv --data-index 1 --condition FULL --seed 7 --output runs/pu-full-s7
uisr material --repository . --train user_train.csv --validation user_validation.csv --data-index 0 --condition FULL --seed 7 --output runs/user-full-s7
```

The same command supports FULL, SAMPLE70, SAMPLE40, NOISE050, NOISE100 and
NOISE200. Original search seeds are 7,27,47,57,67; extension seeds 87,107,127
form a separate cohort. Repeat with each predeclared seed into distinct outputs.
Do not pool smoke tests with formal runs or silently discard failures.

### Representative locking and independent Test

Read-only per-condition aggregation uses saved BIC-selected models and metrics:

```powershell
uisr material-results --results runs/full-s7/results.sqlite3 runs/full-s27/results.sqlite3 runs/full-s47/results.sqlite3 runs/full-s57/results.sqlite3 runs/full-s67/results.sqlite3
```

It reports planned/recorded/missing/incomplete counts, engineering failures,
normal budget/no-model outcomes, model availability, Train/Validation RMSE and
saved native candidate Complexity. It does not invent a new string/AST complexity
measure. Numeric summaries state their valid-value n; IQR is q75-q25 using
NumPy linear quantile interpolation, a declared reporting convention, not a claim
about an undocumented historical quartile implementation. Missing values remain
missing. No posterior, constants, predictions or structure labels are refitted.

Group only the same condition/source Train, Validation split, data RNG identity,
actual budget, scientific source identities and available GP/query/normalization
bindings. Differences are rejected. Original base5 is the default planned cohort;
use --planned-seeds 87 107 127 for the explicit extension3, or explicitly list all
eight seeds for combined8. These cohorts are identified separately by the reported
seed lists and denominators. Duplicate seeds/run IDs and undeclared cohorts are
rejected. A missing record is not silently reclassified as a completed failure.

Before choosing a representative, a researcher must supply structure_review.csv:

```text
run_id,structure_group,review_status
<exact run_id from material-results>,<researcher-confirmed family>,CONFIRMED
```

This is a review-input schema, not example certified data. Preserve constants,
exponents, algebraic equivalence and legal domains when assigning groups. Without
complete review, structure repetition remains UNVERIFIED and model locking is
blocked. All planned runs must be terminal, including actual failures/no-model
outcomes. The frozen rule selects the highest-frequency confirmed family; tied
families are disclosed, then Validation RMSE and lexicographic run_id decide.
Missing Validation metrics in eligible modal families block selection. Test
metrics, even if present in old records, are never selection inputs.

```powershell
uisr material-results --results runs/full-s7/results.sqlite3 runs/full-s27/results.sqlite3 runs/full-s47/results.sqlite3 runs/full-s57/results.sqlite3 runs/full-s67/results.sqlite3 --reviews structure_review.csv --lock full_model_lock.json
uisr material-test --lock full_model_lock.json --test independent_test.csv --output independent_test_evaluation.json
```

The lock is created before Test is opened and cannot overwrite an existing lock.
It binds source result-document SHA identities, reviewed families, the selected
candidate/expression/parameters and Train normalization. Test evaluation validates
this existing lock and unchanged source runs first; it invokes no selector,
search, GP fit or parameter fit. It uses the same safe numeric AST evaluator as
production prediction, with `T_mN/Train_median_T` and `v_mm_s/Train_median_v`.
It neither computes a Test scaler nor applies the internal GP StandardScaler to
the exported expression. A lock explicitly marked Test-selected is rejected.

Test uses the same four-column CSV schema (u_mu is checked but is not used to
reweight ordinary Test RMSE). An identical Train/Validation file cannot be reused
as Test. Users remain responsible for providing genuinely independent, previously
fixed splits. The new evaluation JSON contains Test RMSE, observed/predicted
values and SHA provenance; it never rewrites the search SQLite or its original
Test_status. There is no Test option on search or representative selection.
If a model is undefined/nonfinite on Test, evaluation fails rather than clipping,
refitting or dropping rows. Protect user Test outputs as data, not public code.

## Data

This lightweight distribution is a new publication organization, not a byte-for-
byte copy of the historical frozen experiment package. Per-seed JSONs, historical
approval/source-freeze files, batch managers and development tests are omitted.
The public synthetic resolver reconstructs the same effective configurations
from shared parameters plus dataset/noise/replicate/seed/mode arguments; all 216
formal P0/P1 configurations were compared before exclusion. Resource SHA checks
remain active; historical source identities are not rewritten or asserted equal.
The original research archive and protected release retain the historical files.


Section 4.1 frozen synthetic data and GP resources remain under
experiments/section_4_1/manifests/NEW_SYNTHETIC_V1/. Public configuration is
configs/section_4_1/SYNTHETIC_PUBLIC.json. Its kernel is RBF and formal fit-entry budget is 180 s.

Section 4.2 authorized experimental CSVs are provided byte-for-byte under:

| Material | Train | Validation | Test | Directory |
|---|---:|---:|---:|---|
| Cr2O3 | 264 | 66 | 77 | data/experimental/Cr2O3/ |
| PU | 320 | 80 | 108 | data/experimental/PU/ |

Each directory contains train.csv, validation.csv and test.csv. Columns, in order:
`T_mN,v_mm_s,mu_target,u_mu`. T_mN is tension in mN (not temperature), v_mm_s is
speed in mm/s, mu_target is dimensionless friction coefficient and u_mu is the
positive per-row standard uncertainty. The frozen u_mu values are preserved;
their historical raw uncertainty-propagation provenance is not independently
verified. No split is regenerated.

The public scientific template is configs/section_4_2/MATERIAL_PUBLIC.json:
Matérn 3/2, 900 s fit-entry budget; Add/Sub/Mul/Div/Square/Sqrt/Log/Exp; three
PSRN layers, nine stages (5 slots then eight 7-slot stages), Top-k=30,
chunk=1,000,000, native downsample=20, lambda_rel=0; 80-digit material DM² with
110-digit reference; existing 5/3 stop rule and Train-only Gaussian/BIC.
Train alone determines medians and GP StandardScaler. Exported expressions use
x0=T_mN/Train_median_T and x1=v_mm_s/Train_median_v, without the internal GP scaler.
Train supplies GP training, candidate search and constant fits; Validation is
used after each run's Train/BIC lock and for reviewed cross-seed selection.
Test is used only after representative locking, never for training or selection.
For example, use the matching data/experimental/Cr2O3/test.csv or PU/test.csv
with material-test and the corresponding previously created lock.

Sampling is velocity-stratified with largest-remainder quotas; 40% is nested
inside 70%, preserving source order. Paired Train-only perturbations use
`y_new=y_original+k*u_original*z`, k=0.5,1,2, and
`u_combined=sqrt(u_original**2+(k*u_original)**2)` under independent added noise.
The data seed is 2026111601; data-index 0/1 maps to Cr2O3/PU. Every condition
constructs its own Train-only Matérn posterior; excluded labels, Validation and
Test never enter that fit. Historical material GP caches are not distributed.

These six CSVs are included in the source repository and complete release ZIP,
not in Python sdist or wheel; MANIFEST.in retains prune data. Necessary packaged
algorithm defaults and masks retain their existing packaging rules.
Historical search databases, predictions, raw sensor records and Git history
are not distributed. New runs produce new results; exact reproduction of all
historical trajectories/statistics is not claimed. Some historical scientific
source identities remain UNKNOWN. Earlier nine-operator/120 s material evidence
is a different protocol and must not be pooled with eight-operator/900 s runs.
Section 4.3 is not presented as fully reproduced by this distribution.

## Citation

Software author: Ziting Li. Use CITATION.cff to cite UISR 1.0.0.
Native upstream source attribution is preserved in THIRD_PARTY_NOTICES.md.
The PSE source derives from intell-sci-comput/PSE commit
7105caba63e754150dd3b160443984456ec99cd7.

## License

New UISR source is licensed under the MIT License:
Copyright (c) 2026 Ziting Li. See LICENSE for the complete text.
This notice applies to new UISR contributions, not third-party ownership.
PSE source retains its original Copyright (c) 2024 intell-sci-comput and MIT
license. Preserve third-party notices, source headers and provenance records;
other components retain their applicable licenses. See THIRD_PARTY_NOTICES.md.

The experimental datasets provided in `data/experimental/` are licensed under the Creative Commons Attribution 4.0 International License (CC BY 4.0).

License: https://creativecommons.org/licenses/by/4.0/
Legal code: https://creativecommons.org/licenses/by/4.0/legalcode.en

This data grant covers only these six Section 4.2 CSVs:
- data/experimental/Cr2O3/train.csv
- data/experimental/Cr2O3/validation.csv
- data/experimental/Cr2O3/test.csv
- data/experimental/PU/train.csv
- data/experimental/PU/validation.csv
- data/experimental/PU/test.csv

When using, sharing or adapting these datasets, credit the UISR Section 4.2
Cr2O3/PU dataset source, retain supplied attribution/copyright/license notices
and any rights-holder-designated attribution, link to CC BY 4.0, and indicate
whether changes were made. The supplied CSV bytes are unchanged. No separate
dataset copyright-holder or personal attribution identity is established by
the available records; Ziting Li's software copyright is not a claim of data
ownership. Do not imply endorsement or impose additional restrictions contrary
to CC BY 4.0.

Software MIT terms and experimental-data CC BY 4.0 terms apply separately.
The Section 4.2 data grant does not extend to Section 4.1 synthetic inputs,
third-party resources or any other dataset. Existing provenance and applicable
terms for those resources remain unchanged. Scientific reproduction limitations
and uncertainty-propagation provenance limits stated above remain applicable.
