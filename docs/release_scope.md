# Release scope

The December 2026 update expands this repository from an evaluation toolkit to the project development source.

## Included

- Shared backbone, sparse experts/router, prediction and feedback modules, adapters and action interfaces.
- Data readers, normalization, training, adaptation, checkpoint-selection and evaluation source.
- Historical experiment launchers, aggregation scripts, tests and configurations.
- SO-ARM101 recording, training, inference and live-control source, with a blank device-configuration example.
- Existing aggregate-statistics utilities, protocols and illustrated README.
- RoboChallenge clients with their upstream licenses and attribution retained.

`source_manifest.json` inventories the imported development files and their SHA-256 checksums. It identifies source files, not executed experiments or a checkpoint-to-result mapping.

## External assets

Datasets, raw recordings, model weights, optimizer states, simulator installations, virtual environments, logs and caches are not included in Git. Credentials, device configuration, calibration and editing backups are also excluded. The core algorithm and training implementations are included.

Training and evaluation require the appropriate datasets, checkpoints and environments. Historical launchers may require stage-specific artifacts. This source release does not claim that a fresh checkout reproduces every reported result without those assets. See the [development guide](DEVELOPMENT.md).

## Review copies

The GitHub account identifies its owner. An anonymous review copy requires an independently checked anonymous distribution. This update does not automatically refresh an anonymous mirror.

## Licensing

Project-owned code uses the root MIT license. Code under `external/RoboChallengeInference*` retains upstream CC BY-NC-SA 4.0 licensing and is not relicensed under MIT. See [third-party notices](THIRD_PARTY.md).
