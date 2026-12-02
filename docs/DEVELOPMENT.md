# Development guide

The full development source is included alongside `litec_wam_public`. The model package retains its research name, `sparseroute_wam`.

## Install

Use Python 3.11 or newer. Linux is the primary environment for simulation and training.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[model,vision]'
```

Install the PyTorch build appropriate for your accelerator. `pip install -e .` alone installs the lightweight reporting package; the `model` extra supplies neural-model dependencies. Archive tools use the optional `streaming` extra.

LIBERO, RLBench, PyRep/CoppeliaSim, LeRobot and robot drivers require their own environment setup. Follow their upstream installation instructions and use versions compatible with your data and hardware. The RoboChallenge requirements are in `external/RoboChallengeInference*/requirements.txt`.

## Source layout

- `src/sparseroute_wam/models/sparse_joint_wam.py`: shared model, sparse dynamics and action generation.
- `src/sparseroute_wam/models/embodiment_isolated_wam.py`: embodiment adapters and action interfaces.
- `src/sparseroute_wam/models/rlbench_isolated_wam.py`: RLBench configuration.
- `src/sparseroute_wam/data/`: LIBERO, CALVIN and ARX5 data readers and normalization.
- `scripts/`: training, adaptation, evaluation, collection, aggregation and historical launchers.
- `tests/`: model, dataset and evaluation unit tests.
- `configs/` and `config/`: experiment configurations.
- `lebero realrobot/`: dual-arm recording, inference and control. The original directory spelling is retained because scripts refer to it.
- `lebero realrobot/training/`: SO-ARM101 models, refinement and diagnostics.
- `external/`: the two RoboChallenge client revisions used by the project, with local adaptations and upstream licenses.
- `src/litec_wam_public/`: aggregate-statistics and interface utilities.

## Main entry points

Run from the repository root after installing the model extra:

```bash
python scripts/train_libero_short.py --help
python scripts/evaluate_libero_open_loop.py --help
python scripts/train_eiwam_arx5.py --help
python scripts/train_libero_latent_feedback.py --help
```

A short LIBERO training example is:

```bash
python scripts/train_libero_short.py \
  --manifest /path/to/libero_manifest.json \
  --output-dir results/libero_example \
  --steps 20
```

This example is not the full training schedule behind a reported result. Supply actual data and a manifest compatible with `LiberoHDF5Dataset.from_manifest`. ARX5 adaptation also requires a base checkpoint. Evaluation requires matching weights, preprocessing and configuration.

For SO-ARM101, inspect `training/train_multitask.py` and `training/train_paper_joint_refinement.py` inside `lebero realrobot/`. Their input arguments refer to assets produced by corresponding preparation stages; private recordings and weights are not included.

## Historical launchers and paths

Some `phase*` launchers retain the original workspace `/root/blockdata/SparseRoute-WAM-Paper`, environment paths, ports and named experiment artifacts. Adjust these paths and inspect commands before running them. Earlier scripts may require earlier checkpoints or manifests not included in Git.

The presence of a script does not establish that its experiment was completed or produced a particular score. Aggregate reporting utilities remain separate from raw evidence. This release adds no new experimental results.

## Tests

```bash
python -m unittest discover -s tests -p 'test_statistics.py' -v
python -m unittest discover -s tests -p 'test_embodiment_isolated_wam.py' -v
python -m unittest discover -s tests -p 'test_cross_embodiment_retention.py' -v
```

Integration tests may require datasets, simulators or historical artifacts. `test_libero_and_model.py` uses `LIBERO_TEST_FILE` and skips its real-data test when unset. Skips are not completed benchmark evaluations.

## Robot configuration

Copy `lebero realrobot/config.example.json` to `config.json` and fill in your ports, camera assignments and calibration. Local configuration is ignored by Git. Live-control entry points move hardware: complete device checks and inspect motion limits before execution. Installation and software tests do not run live robot trials.

Supply remote-evaluation credentials through the existing argument/environment interfaces. Account tokens, private keys, device mappings and personal calibration are not distributed.
