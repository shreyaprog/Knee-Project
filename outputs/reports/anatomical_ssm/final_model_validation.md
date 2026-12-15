# Final coordinate SSM implementation status

## Models

Final coordinate-based models are saved at:

- `data/models/femur_ssm.npz`
- `data/models/tibia_ssm.npz`

They reuse the existing 102-subject GPA/SVD PCA fits in the provisional artifacts; no refit was needed. Provisional files remain unchanged. The final NPZs preserve the existing loader keys and add original reference node IDs, element IDs and original node-ID connectivity. Complete all-subject coordinates, including unused nodes, remain in the processed coordinate datasets.

| Bone | Subjects | Surface points | Faces | Retained modes | Variance retained | Training RMSE mean / max |
|---|---:|---:|---:|---:|---:|---:|
| Femur | 102 | 49,767 | 99,530 | 8 | 95.404% | 28.876 / 32.247 |
| Tibia | 102 | 20,296 | 40,588 | 15 | 95.351% | 34.188 / 35.528 |

The PCA criterion is the smallest leading-mode count reaching 95% cumulative explained variance. Reconstruction error is RMS vertex distance in native coordinate units after rigid projection to the model frame; these are training-set errors, not held-out accuracy estimates. Units remain unknown.

## Validation

Both models load through `StatisticalShapeModel.load` with the expected bone name. Means and components are finite; eigenvalues are positive and descending; explained-variance ratios match eigenvalues divided by the full fitted variance; component orthogonality error is below 2.2×10⁻¹⁵. In-sample projection and reconstruction succeeded for all 102 shapes per bone with finite outputs. Reference node IDs, element IDs, node-ID connectivity, and faces match the processed coordinate arrays exactly.

The mean meshes are finite, one-component, watertight, winding-consistent and contain no exactly degenerate triangles. This is a property of the PCA mean, not a repair or validation of the original subjects. Original input surfaces still contain exact-zero triangles: median 7,568 femur (9.05%) and 231 tibia (1.06%). Their IDs and coordinates remain unaltered and are documented in `degenerate_geometry_investigation.md`.

The existing `KneeReconstructor` accepted both models and synthesized mean meshes with the expected vertex and face arrays. The ordinary `data/models` paths already used by the CLI and API now resolve to these files. API status and the existing frontend distinguish available shape models from projection-ready models. Synthetic-demo models were isolated under `data/synthetic/models` so that the demo cannot overwrite the anatomical models.

## Physical X-ray readiness

**Physical X-ray projection remains blocked.** The DU register units and axis convention are unverified, while the reconstruction code interprets pose, voxel spacing and projection geometry in millimetres and the project’s anatomical XYZ frame. The final models record `units: unknown`, `axes: unverified`, and `physical_projection_ready: false`. The CLI and API now reject physical reconstruction with these models until that frame is confirmed. The API reports their DU provenance and readiness separately from file availability.

No DRR or X-ray reconstruction was run. No patient-specific accuracy is claimed. The model geometry warning remains separate from PCA numerical validity and must be considered even after coordinate calibration is resolved.

## Test evidence

- `tests/test_ssm.py` and `tests/test_reconstruction.py`: **7 passed**.
- Loader, topology-ID round-trip, PCA properties, and `KneeReconstructor` synthesis checks: passed.
- CLI and API readiness probes: correctly blocked physical projection due to the unverified coordinate frame.

Machine-readable details: `final_model_validation.json` and `final_model_integration_checks.json`.
