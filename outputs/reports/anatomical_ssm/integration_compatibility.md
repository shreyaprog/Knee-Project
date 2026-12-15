# Integration compatibility

Candidate NPZs use the existing `StatisticalShapeModel` serialization and load API, and were read back successfully. However, the source surfaces contain zero-area triangles (9.05% femur and 1.06% tibia), so no final models remain in `data/models/` and integration is blocked pending a documented geometry disposition. PCA uses corresponded surface nodes and preserves shared S3 connectivity; the separate processed coordinate datasets retain original node IDs, element IDs/connectivity, all node coordinates (including unused nodes), and subject IDs. Model coordinate units remain unknown and axes unverified. Physical X-ray projection is not validated. No X-ray or OAI code/data were changed.

## Implementation update (2026-12-15)

The two final coordinate SSM files now exist in `data/models/` and load through the existing loader and reconstructor synthesis interface. Their source node IDs and connectivity are embedded as additional NPZ arrays and match the processed data. Surface defects remain documented separately. API/CLI physical reconstruction is intentionally gated because the register coordinate units and axes are still unverified; see `final_model_validation.md`.
