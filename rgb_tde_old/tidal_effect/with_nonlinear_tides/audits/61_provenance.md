# Audit 61: input provenance and model hash inventory

Status: PASS. No source or data mismatch was found.

## Scope and method

Read every regular member of the uploaded `PerTDE-main.zip` archive and compared its SHA256 with the corresponding extracted source file. Checked both retained legacy files directly against the archive, then checked every raw stellar source file referenced by `data/manifest.json` against both the original archive and its manifest hash. Recomputed each aggregate raw-input hash with the converter's sorted-JSON definition, loaded every portable NPZ without pickle, and verified its mode count, retained mode orders and aggregate source hash.

The deliverable `PROVENANCE.json` records the input archive hash, immutable legacy and data hashes, all portable model hashes, observed runtime versions and limits on branch identification. Mutable solver source and simulation outputs are left for the final package checksum inventory.

## Findings

- Original archive: `PerTDE-main.zip`, 77967203 bytes.
- Archive SHA256: `36c7b847a57ed0492cd8b2938297a74725911759cab0ddc3d1ffade605e96c06`.
- All 947 regular archive files match the extracted snapshot.
- Both retained legacy files are byte-identical to their original archive members.
- All 844 unique raw stellar files referenced by the conversion manifest match the archive and manifest.
- The gamma table matches both its archive member and manifest hash.
- All 25 portable stellar models load and contain a total of 794 radial modes, with five STF components per mode in the new solver.
- All individual portable NPZ hashes are recorded in `PROVENANCE.json`.
- Observed runtime: Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8, Pillow 12.3.0.

## Revision and rights limits

The archive and root folder are named `PerTDE-main`. That is evidence of a snapshot naming convention, not proof of its Git branch or commit. The upload has no Git history or commit metadata from which an exact revision can be established. The provenance record does not assign an invented commit and does not relicense the original source or data.

## Files produced

- `PerTDE-binary/PROVENANCE.json`
- `audits/61_provenance.md`

No scientific solver source was modified.
