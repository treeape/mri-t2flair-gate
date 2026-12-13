# Reproducing the T2w-to-FLAIR evaluation

The [G4 results](https://github.com/treeape/mri-t2flair-gate/tree/g4/results/test) and the [G3 analysis plan](https://github.com/treeape/mri-t2flair-gate/blob/g3-freeze/configs/eval_frozen.yaml) define the experiment. The G5 checkout adds a table generator and verification records. The course team may revise manuscript wording independently of these results.

## 1. Verify the two tables without downloading any scans

Save the supplied course/B folder outside the clone first. These examples assume it is next to the new repository as ../course/B when run at the repository root. A later checkout of g5 does not include the course helpers. Use a full Git clone with LF line endings. On Windows the P4 exporter compares the frozen YAML byte for byte. If you see a configuration mismatch, run git ls-files --eol configs/eval_frozen.yaml and use the clean clone below to obtain w/lf. A downloaded source ZIP lacks the annotated tags used by the verification code.

```bash
git clone -c core.autocrlf=false https://github.com/treeape/mri-t2flair-gate.git
cd mri-t2flair-gate
git fetch --tags
git checkout --detach g5
python scripts/generate_paper_tables.py --check
```

With Python 3.11 and Git this verifies the two LaTeX tables against G4. It reads the signed records directly. It does not rerun image analysis.

## 2. Recalculate the statistics and three plots without image files

Use a fresh Python 3.11 environment. On Windows, replace the activation line with `.\.venv\Scripts\Activate.ps1` in PowerShell. All replay output directories must be new except in compare mode.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements_eval.txt
python -m pip check
python ../course/B/replay.py summary --out tmp/summary
```

This reads the signed image, uncertainty and segmentation CSVs plus the intake record. It reruns the statistical analysis and reproduces the sharpness plot, H2 forest plot and lesion volume strata plot. It checks all 82 numeric cells in Table II and all three primary decisions, effect estimates, intervals and adjusted p-values. The numerical comparison tolerance is 1e-12. Font and library differences can affect PNG hashes.

The observed maximum absolute difference was zero. H1 and H2 met their joint criteria. H3 received partial support. G-b reduced mean FH by 56.65% relative to S_w1. The mean paired difference for G-b minus Global was −4.36 mm³ (95% CI, −25.95 to 17.23). See the [comparison CSV](https://github.com/treeape/mri-t2flair-gate/blob/g5/results/reproducibility/G5_main_table_comparison.csv) and [primary results](https://github.com/treeape/mri-t2flair-gate/blob/g4/results/test/primary_endpoints.md).

## 3. Re-evaluate the archived predictions

Request **B_Replay_Inputs_PRIVATE.zip** and its SHA-256 sidecar from the course research team, members B or A. Use the course submission channel for access. The SHA-256 of the outer ZIP is 2eed8fa7d96820f27f2d99b90329eaf4008482e78e932ab535f3bdf1cf6f5924. The original large files are separate from the public source repository. Extract the outer ZIP to a sibling folder named `inputs`. Keep the inner archives intact. Compare the files to [INPUTS.sha256](INPUTS.sha256).

| Path inside inputs | Purpose |
| --- | --- |
| proc_v1.tar | Preprocessed scans and labels. The helper extracts the 73 held-out cases only. |
| A_to_B_P4_test_predictions.zip | Nine runs, 657 NPZ files, 803 arrays. |
| A_to_B_P4_test_predictions.zip.sha256 | SHA-256 and the exact archive name. |
| checkpoints/SEG_flair_s42/best.pt | Segmentation checkpoint for the real and synthesized scans. |

From the root of the G5 clone, use these commands in the evaluation environment. The first command is optional. Full mode repeats intake and uses a separate directory.

```bash
python ../course/B/replay.py intake --tar ../inputs/proc_v1.tar --zip ../inputs/A_to_B_P4_test_predictions.zip --out tmp/intake
python ../course/B/replay.py full --tar ../inputs/proc_v1.tar --zip ../inputs/A_to_B_P4_test_predictions.zip --seg ../inputs/checkpoints/SEG_flair_s42/best.pt --out tmp/full
```

The script runs the Python modules behind [reproduce_eval.sh](https://github.com/treeape/mri-t2flair-gate/blob/g5/scripts/reproduce_eval.sh). It verifies the archive and each entry against the frozen cohort, scores the images, exports and measures segmentation masks, writes summaries and figures, then compares the numbers with G4. It uses the original checksums in addition to the sidecar. The staged inference-only T2w files from stage_p4_inputs lack the labels and FLAIR needed for scoring.

Full mode uses CPU by default, which may be slow. To use a separate CUDA interpreter, append `--cuda-python /path/to/gpu/python` to the full command. The recorded run used Python 3.11.18, NumPy 1.26.4, SciPy 1.13.1, pandas 2.2.3 and torch 2.8.0+cpu. Mask export used a separate Python 3.9.25 environment with PyTorch 2.7.1+cu118, NumPy and PyYAML on an RTX 3060 Laptop GPU. Mask inference used FP32 with TF32 off and batches of eight. Different devices may yield slightly different segmentation results. Inspect any differences. The [original execution record](https://github.com/treeape/mri-t2flair-gate/blob/g5/handoff/20261207_B_to_A_G5_review.md) gives the exact commands and the [comparison report](https://github.com/treeape/mri-t2flair-gate/blob/g5/results/reproducibility/G5_reproduction_verification.json) gives the measured agreement.

## 4. Rebuild the processed data if the TAR is missing

Download [MSD Task01 Brain Tumour from AWS](https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar) and save it under `../inputs`. See [Antonelli et al., Nature Communications (2022)](https://doi.org/10.1038/s41467-022-30695-9). The raw archive is 7,608,266,240 bytes. Verify it before extracting. Use a separate checksum file because the packaging command updates its checksum file.

```bash
python scripts/verify_g0_data.py ../inputs/Task01_BrainTumour.tar
python -c "from pathlib import Path; Path('tmp/rebuild/raw').mkdir(parents=True); Path('tmp/rebuild/checksums.txt').write_bytes(Path('data/checksums.txt').read_bytes())"
tar -xf ../inputs/Task01_BrainTumour.tar -C tmp/rebuild/raw
python -m src.data.preprocess --raw tmp/rebuild/raw/Task01_BrainTumour --out tmp/rebuild/proc --workers 2 --norm_csv tmp/rebuild/norm.csv
python -m src.data.package_proc --proc tmp/rebuild/proc --norm tmp/rebuild/norm.csv --out tmp/rebuild/proc_v1.tar --checksums tmp/rebuild/checksums.txt
```

Compare the resulting hash with [the tracked checksums](https://github.com/treeape/mri-t2flair-gate/blob/g5/data/checksums.txt). If it agrees, pass the rebuilt path to --tar. If serialization differs, obtain the original TAR for the frozen replay. Keep the tracked checksums and frozen configuration unchanged.

## 5. Regenerate predictions only if needed

The previous steps use existing predictions and require only the SEG weight for full scoring. **Fresh synthesis** needs all nine original generation checkpoints from member A’s training archive. Check each file against [eval_frozen.yaml](https://github.com/treeape/mri-t2flair-gate/blob/g3-freeze/configs/eval_frozen.yaml). Under ../inputs/checkpoints, use the exact run names and file names below.

```text
C_t2_s42/best.pt
S_t2_w1_s42/last.pt
S_t2_w3_s42/last.pt
S_t2_w0.3_s42/last.pt
DNI_t2_w1_a0.2/blend.pt
DNI_t2_w1_a0.4/blend.pt
DNI_t2_w1_a0.6/blend.pt
DNI_t2_w1_a0.8/blend.pt
DNI_t2_w1_a0.7364104020/blend.pt
```

Use Python 3.11 with CUDA-enabled PyTorch and the [inference dependencies](https://github.com/treeape/mri-t2flair-gate/blob/g5/requirements.txt) in a separate environment for the GPU group. The original run used a T4. The CPU group exports the ninth run at the validation-selected DNI coefficient. Each export produces a different ZIP and sidecar. Combine them, then switch back to the pinned evaluation environment.

```bash
python -m scripts.stage_p4_inputs ../inputs/proc_v1.tar tmp/test_inputs
python -m scripts.export_p4 --group gpu --inputs tmp/test_inputs --checkpoints ../inputs/checkpoints --work tmp/export_gpu
python -m scripts.export_p4 --group dni --inputs tmp/test_inputs --checkpoints ../inputs/checkpoints --work tmp/export_dni
python ../course/B/join_exports.py tmp/export_gpu/A_to_B_P4_test_gpu_predictions.zip tmp/export_dni/A_to_B_P4_test_dni_predictions.zip tmp/reexport.zip
python ../course/B/replay.py full --new-export --tar ../inputs/proc_v1.tar --zip tmp/reexport.zip --seg ../inputs/checkpoints/SEG_flair_s42/best.pt --out tmp/independent
```

A new ZIP has its own digest. Only use --new-export for a fresh combined delivery. The script still verifies the new digest, per-file hashes, frozen settings, registered checkpoints and cohort. Keep the original G4 comparison separate.

**If original weights are unavailable**, repeat the [P3 training procedure](https://github.com/treeape/mri-t2flair-gate/blob/g5/README.md) as a new experiment. Run the following commands in a clean clone with the verified TAR.

```bash
python -m scripts.stage_p3_inputs ../inputs/proc_v1.tar data/raw/p3_production/20261204_P3_train_val_proc_v1.tar
python -m scripts.make_p3_colab --data data/raw/p3_production/20261204_P3_train_val_proc_v1.tar --cu-limit 70
```

Use the generated source and data archives with 20261204_P3_formal.ipynb. Run C, S_w1, SEG, S_w3, S_w0.3 and export in order with EXPORT_W03 enabled. The export builds the DNI grid. See the [matched DNI implementation](https://github.com/treeape/mri-t2flair-gate/blob/g5/scripts/export_matched_dni.py) for the validation-selected blend. Fresh training can produce new hashes and requires a new validation and freeze before testing. The original freeze rejects substituted weights. The signed numerical results remain available through steps 1 and 2.

## Verification scope

The course team previously reproduced the full 73-subject analysis from predictions using the recorded commands. For this distribution, we ran the table check and summary helper in a clean G5 clone, checked all original input and prediction hashes, repeated preprocessing and image scoring for BRATS_002, and verified the two-group join by splitting and rejoining the archived predictions. The summary helper reproduced all 82 values and the three aggregate plots exactly. We did not retrain, run new synthesis or repeat the complete 73-case pipeline with this wrapper.
