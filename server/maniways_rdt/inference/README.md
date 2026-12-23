# Integrated ManiWays PickCube runtime

This directory contains the runtime-only implementation used by `PickCubeModel`.
It preserves the reference checkpoint's strict model, normalization, SigLIP,
Body Style, deterministic sampling, and provenance contracts.

The policy entry point is `eval_sim.pickcube_policy.PickCubePolicy`. Model
weights and checkpoints are deliberately not stored here; configure them in
`config/model.yaml`.

The implementation was integrated from the supplied inference bundle. Training,
collection, and deployment entry points are intentionally not used by the server.
