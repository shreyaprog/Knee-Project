# Anatomical SSM preparation and PCA report

> Implementation update (2026-12-15): the candidate fits were packaged as loader-compatible final coordinate SSMs at `data/models/femur_ssm.npz` and `data/models/tibia_ssm.npz`. Their 95% PCA criteria and numerical checks passed. Physical projection remains disabled until DU register units and axes are verified. See `final_model_validation.md` for the current status; the analysis below records the earlier audit state and geometry findings.

> **Status: candidate analysis only.** The correspondence checks passed, but post-fit geometric validation found zero-area triangles in the source surfaces. Final model files were therefore withdrawn from the application model directory and preserved as candidates. Do not integrate them until the source geometry issue is resolved and the models are rebuilt and revalidated.

## Data and correspondence

All 102 femur and 102 tibia Abaqus files parsed. Node IDs and ordered S3 element connectivity agree exactly within each bone. The shared topologies are watertight and winding-consistent. All coordinates are finite. Surface-area MAD screening found no review outliers. Surface area ranges (min / median / max) are 16,754 / 23,887 / 34,129 native units² for femur and 12,441 / 17,480 / 25,745 native units² for tibia.

Geometric validation found distinct surface node IDs with identical coordinates, causing zero-area triangles. Femur: median 7,568 degenerate triangles per subject (range 1,464–25,436; 9.05% of all triangles). Tibia: median 231 (range 20–2,600; 1.06%). This fails the anatomical surface validity gate despite the matching connectivity and watertight topology. No nodes or triangles were merged, removed, or silently repaired.

Femur files have 49,770 total nodes, of which 49,767 are surface referenced and 3 are unused (IDs 49768–49770). Tibia files have 20,300 total nodes, 20,296 referenced and 4 unused. The unused coordinates are retained in the processed arrays, but excluded from the triangle surface and PCA. Their exact semantic role is not identified by the source; the dataset description mentions registered nodal coordinates and connectivity but does not label these records as landmarks. They are therefore reported as unreferenced nodes, without a definitive anatomical interpretation.

Source documentation describes the files as registered models in the final “register” space and gives surface node counts. It does not specify the coordinate units or axis labels for these registered coordinates. No unit conversion was applied. See the [University of Denver dataset record](https://digitalcommons.du.edu/anatomical_variation_knee/1/).

## Subject metadata and MAT investigation

The 102 model IDs map uniquely to the subject metadata and femur/tibia measurement CSVs. Raw CSV row values are preserved in the subject mapping JSON. Apostrophe-wrapped measurement IDs are normalized only as join keys. Parameter-definition CSVs remain untouched.

The 102 `Nodes2D_ColumnFormat` cells in `Registers.mat` were assigned to INP IDs through all-pairs geometric rigid alignment and a one-to-one assignment, not presumed ordering. The assignment is unique for both bones; residuals are about 2.9×10⁻⁵ native units. MAT measurement vectors were matched against the corresponding CSV values. The direct CT-to-register matrices agree with the composition of the three intermediate transforms to 2.27×10⁻¹³ maximum absolute difference. `MD` is an opaque MATLAB MCOS table object and could not be decoded by SciPy; its contents are not inferred. Detailed dimensions and notes are in `mat_registration_investigation.json`.

## PCA and in-sample reconstruction

For diagnostic purposes, a full PCA was computed before the geometric defect was detected; these values are candidate-only and must not be interpreted as approved SSMs. GPA converged in 3 iterations for each complete collection. Scale normalization was disabled so size variation remains in the model. The retained component count is the minimum number reaching 95% cumulative explained variance.

| Bone | Subjects | Surface vertices | Modes retained | Cumulative variance | Mean in-sample RMSE | Maximum in-sample RMSE |
|---|---:|---:|---:|---:|---:|---:|
| Femur | 102 | 49,767 | 8 | 95.40% | 28.88 | 32.25 |
| Tibia | 102 | 20,296 | 15 | 95.35% | 34.19 | 35.53 |

Errors are RMS Euclidean vertex distances in **native coordinate units**, after the existing `project` method’s rigid alignment. They are training-set diagnostics, not independent generalization estimates. The five-subject pilot converged in 3 GPA iterations per bone; because its maximum PCA rank is only 4, it was used as a pipeline check, not to select final modes.

The candidate shape variation renders and mean meshes are under `outputs/visualizations/anatomical_ssm/`. Candidate NPZs are retained under `outputs/reports/anatomical_ssm/provisional_models/`; they were successfully read by the existing model loader and their dimensions/faces match the coordinate datasets. Candidate component orthogonality error is below 2.2×10⁻¹⁵. The application model directory contains no generated final SSMs.

## Limitations

The consistent registration correspondence supports PCA, but the source zero-area surface triangles prevent approving the anatomical meshes for model integration. Repair would alter source geometry/correspondence and needs an explicit, documented data-preparation decision. Physical units and axis convention also remain unverified, and no X-ray projection/reconstruction experiment was run. The OAI and X-ray datasets were not changed or integrated.
