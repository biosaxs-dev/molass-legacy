# molass_legacy changelog

Newest first. This file ships inside the installed package, next to `CONTEXT.md`. It is the engine under `molass`
(`pip install molass`), which is what you call; most users never import `molass_legacy` directly. Issue numbers are of
`biosaxs-dev/molass-legacy` unless written out. Versions before 1.7.2: see the git tags.

Headings: **Changed (behavior)**, **Added**, **Fixed**, **Requires**.

## 1.7.7 (2026-12-25)

Headline: ALMERGE receives concentration-normalized profiles.

### Changed (behavior)
- **ALMERGE input is divided by concentration** (#106): intensity and error are divided by each frame's concentration before calling ALMERGE, and the result is scaled to the highest used concentration. Earlier versions passed measured intensities directly and could under-correct interparticle effects; results can change.

### Fixed
- Exclude frames with nonpositive concentration from the ALMERGE input.

### Requires
- `molass>=1.1.2`.

## 1.7.6 (2026-12-22)

Headline: the EDM rigorous optimizer no longer clips a `c_inj` start that lies outside the usual bounds.

### Changed (behavior)
- **The c_inj bound of the EDM rigorous optimizer follows a start outside the usual bounds** (`ModelParams/EdmParams.py`, `get_xr_per_comp_bounds`; biosaxs-dev/molass-library#477). The bounds were `0.02 x the largest c_inj` to `min(5.0, 2 x the largest c_inj)`; a start outside them (OAGI_INTERPARTICLE: `c_inj` 9.37 above the cap 5.0 in the default EDM estimate; a weak component 50 or more times smaller than the strongest, floor 0.05 against 0.096; 49 of 244 inventory sets have a `c_inj` start outside the bounds) was clipped by scipy into the bounds, which is another model. A component whose start is outside now gets `0.5 x` to `2 x` its own start (fixed at the first call, grown and never narrowed); components inside the usual bounds keep them. Effect on a run (whether the clipped start harmed it) is not measured.

## 1.7.5 (2026-12-16)

Headline: the EDM rigorous optimizer no longer clips a start whose `a` is larger than 5.

### Changed (behavior)
- **The upper bound of the K_SEC parameter `a` of the EDM rigorous optimizer follows the start** (`ModelParams/EdmParams.py`, `get_xr_per_comp_bounds`; biosaxs-dev/molass-library#475). The bound was 5.0 for every data set; a start with a larger `a` (OAGI_INTERPARTICLE: 110 and 163; 17 % of 248 sets have an `a` above 5.0 after `upgrade('edm')`, among them the bundled `SAMPLE1`) lay outside the bounds, scipy clipped it to the bound (the start SV fell from 85.8 to 48.4), and every basin-hopping job started from that point and could not improve on the start. The bound is now `max(5.0, 3 x the largest a of the start)`, fixed at the first call (and grown if a later vector exceeds it). Starts with `a` of 5.0 or less have the same bounds as before.

## 1.7.4 (2026-12-03)

### Changed (behavior)
- Nothing in the results. The `area ratio=` / `guess_init_params: M2=` lines of the EDM, RobustEDM, LognormalPore and Tripore start
  estimators (called directly, outside `upgrade()`, which already discards the legacy output) go to `logging` at DEBUG instead of stdout
  (biosaxs-dev/molass-library#429).

### Fixed
- #105: `edm_func` (the linear, `b = 0` branch) no longer overflows with a `RuntimeWarning` for times before the injection
  reaches the outlet; `exp(-V)` is evaluated only where it is needed. Values are unchanged.
- biosaxs-dev/molass-library#410: parallel runs of one script no longer fail at start-up. The fixed `access_test` probe file
  in the settings folder is replaced by `check_folder_writable` (a unique temporary file), and the folder creation in
  `make_py_file_path` / `make_pickle_file_path` tolerates a concurrent creator.

### Requires
`molass>=1.1.2`; `molass` 1.4.0 pairs with this release (its `molass_legacy>=1.7.4` pin).

## 1.7.3 (2026-11-18)

### Changed (behavior)
- Nothing changes for existing code or results. The manifest progress below needs `molass` 1.3.0: the call is made only when the
  installed `molass` has the option, so an older `molass` is unaffected.

### Added
- `MOLASS_SETTINGS_NAME` (environment variable) overrides the script name that `BasicUtils.exe_name()` uses for the settings
  folder, so that parallel runs do not share one (biosaxs-dev/molass-library#393).
- The optimizer subprocess (`optimizer_recipe.py`) keeps `RUN_MANIFEST.json` current while it runs, through
  `create_optimizer_from_recipe(..., watch_manifest=True)` of `molass` (biosaxs-dev/molass-library#397).

### Fixed
- `FlangeLimit`: no `UnboundLocalError` when no flange candidate is found (#104).

### Requires
`molass>=1.1.2`; `molass` 1.3.0 or later for the manifest progress.

## 1.7.2 (2026-10-30)

### Changed (behavior)
- The EGH `tau` and EDM `b` bounds follow `fronting_flags` (one bool per component, set by `molass`): only a flagged component may
  front (biosaxs-dev/molass-library#350). Recipes written before the policy was recorded keep the former bounds.

### Fixed
- `Edm.edm_func` skips points with `tau/RPe <= 0` in the nonlinear branch (biosaxs-dev/molass-library#341); the `Edm` class
  documents that it fails for `b = 0` and which functions handle it.
