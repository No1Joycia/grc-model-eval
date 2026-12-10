# Reproduction and provenance

New work starts at the [quickstart](quickstart.md). Historical candidate training
and the reusable pipeline's engineering tests are separate workflows.

The [final model manifest](../models/final-nanbeige/manifest.json) identifies the
selected final Nanbeige artifact, training record and exports. The
[development report](../reports/model-development/README.md) links aggregate
results to private evidence. Private Drive snapshots contain the exact datasets,
recipe, environment, adapter/checkpoints and full logs; the public repository
contains metadata and synthetic examples only.

For an interrupted reusable-pipeline run, restore a trusted exact snapshot,
install its `pipeline-code` in its own controller environment, run fresh preflight
and resume as described in the quickstart. Preserve the original execution
allowance and fingerprints. Do not edit identities or reuse a newer install to
bypass a mismatch. Historical models used their frozen experiment scripts;
they are not retroactively claimed as outputs of the reusable pipeline.

The handoff retains runtime fingerprint
`8b58d962bae886de43479f7748b1231a59c22ba08820e5e8efd1275bc4fcb262`.
The frozen v1 wheel SHA-256 is
`66ee64f271b70cc6df7d43ed1a9c0586540f4832f025ee49918c7766ad647715`.
Documentation, tests and notebook paths are integrated here without changing
those runtime modules. Repository integration checks do not constitute another
GPU qualification. Original qualification metadata remains in
[qualification.json](../reports/pipeline-validation/qualification.json).

Do not publish tokens, raw benchmark answers, training releases or complete
snapshots in Git. Viewer access to private artifact folders must be arranged
separately. A maintainer-approved Git release should be built from the exact
reviewed commit; no new release or ownership transfer is implied by this branch.
