# Degenerate geometry investigation

## Scope and conclusion

This is a read-only investigation. Raw INPs/STLs, processed coordinate datasets, candidate PCA files, and application code were not changed. Analysis outputs are in this report folder; diagnostic images are in `outputs/visualizations/anatomical_ssm/degenerate/`.

**Recommendation:** do not merge nodes or remove triangles in the current training arrays. Neither correction has a single exact ID mapping or element mask that works across all 102 subjects. Keep the registered coordinate arrays for controlled coordinate-only research, with the original node IDs, and defer anatomical SSM approval until the data provider or registration pipeline can explain and adjudicate the collapsed geometry. The provisional PCA files remain unapproved.

## 1. Duplicate coordinates

Duplicate groups were defined by exact equality of parsed float64 XYZ values. Source INP coordinate fields are printed to four decimal places. “Approximate pairs” below are non-exact coordinate pairs within a descriptive distance of 0.001 native units; the threshold is reported against the text precision, not used to merge anything.

| Bone | Exact duplicate groups per subject, min / median / max | Surface nodes in duplicate groups, min / median / max | Unique exact groups across cohort | Exact node pairs coincident in every subject |
|---|---:|---:|---:|---:|
| Femur | 728 / 3,661 / 11,042 | 1,471 / 7,468 / 23,844 | 91,592 | 0 |
| Tibia | 10 / 116 / 1,271 | 20 / 232 / 2,576 | 9,769 | 0 |

No exact duplicate-coordinate group signature is shared by all 102 subjects, and no original node-ID pair that coincides in any subject is exactly coincident in all 102. Some pairs recur in many subjects: the highest-frequency groups are listed in the cohort-frequency CSVs. This is a subject-dependent pattern, not one common set of nodes that can safely be collapsed for every model.

There were 11 non-exact pairs within 0.001 native units across five femur subjects and one such tibia pair in one subject. Full pair IDs and distances are in the `*_approximate_node_pairs_le_1e-3.csv` files. Exact and approximate pairs are not merged.

The 3 femur and 4 tibia unreferenced nodes do not duplicate any surface coordinate or one another in any subject. They are separate from the surface-node duplication issue.

## 2. Degenerate and small triangles

Triangle area was computed in float64 from the three INP vertex coordinates. An **exact zero-area** face is defined by a computed cross-product norm of exactly zero; no arbitrary geometric cutoff is used for this count. Nearly all such faces contain two or more distinct node IDs from the same exact-coordinate group. Across subjects, the median count of zero faces attributable to coincident node groups equals the median exact-zero count for both bones; at most five extra collinear-but-distinct femur triangles occur in an individual case, and no extra tibia case was observed.

| Bone | Exact zero elements per subject, min / median / max | Exact-zero fraction of all subject facets | Distinct element IDs degenerate at least once | Element IDs degenerate in all 102 |
|---|---:|---:|---:|---:|
| Femur | 1,464 / 7,568 / 25,432 | 9.046% | 87,625 | 0 |
| Tibia | 20 / 231 / 2,600 | 1.064% | 16,198 | 0 |

Full element IDs and their original node IDs are recorded per subject under `degenerate_subjects/<bone>/<subject>.json`; element-ID frequencies across subjects are in `*_degenerate_element_subject_frequency.csv`.

For nonzero small-area triangles, the report gives positive-area quantiles and descriptive bins at 10⁻⁸, 10⁻⁶, and 10⁻⁴ times that subject’s median positive face area. These bins are descriptive, not pass/fail thresholds. A separate rounding-sensitivity count uses the source’s four-decimal coordinate precision. With each printed coordinate rounded by at most 0.5×10⁻⁴ per axis, the per-vertex Euclidean error bound is `ε = √3 × 0.5×10⁻⁴`; each edge perturbation is at most `2ε`. For triangle edges `e1` and `e2`, the conservative area perturbation bound used is `0.5 × (2ε|e1| + 2ε|e2| + (2ε)²)`. The median number of positive-area faces at or below that bound is 61 per femur and 5 per tibia (ranges 9–697 and 0–70). This flags faces whose areas may be sensitive to the published decimal precision; it does not label them degenerate.

## 3. Topology, regions, and continuity

Before any simulated correction, the node-ID graph is one connected component per model, with zero boundary edges and zero edges incident to more than two triangles. The triangle winding is consistent. This establishes combinatorial closure; it does **not** establish that the embedded geometric surface is non-collapsed. Coincident nodes remain different topological vertices, so the source can be topologically closed while several triangles have zero geometric area.

The INPs contain one triangular element block (`TYPE=S3`, `ELSET=Instance2D`) and no anatomical subregion labels. Coincident nodes often have different element neighborhoods; the per-subject reports count duplicate groups with pairwise-disjoint incident element stars. The mesh remains globally connected through other vertices, but the available files do not show whether these local stars correspond to intentionally separate anatomical patches. Edge incidence is checked, but a complete vertex-link manifold test was not performed; vertex-level non-manifold configurations therefore remain unresolved. No named anatomical boundary or region can be assigned from these INPs. None of the exact duplicates involve the unused nodes.

## 4. Simulated corrections

### A. Merge exact coordinate duplicates

For each subject independently, duplicate groups were mapped to the lowest original node ID as a deterministic representative. No original identifier was changed in any source or processed array. After remapping, faces with repeated vertex indices and duplicate faces were excluded **only in the simulation**.

| Bone | Nodes merged, median | Faces collapsed by merge, median | Faces removed after merge, median | Boundary edges after simulated cleanup, min / max | Subjects with non-manifold edges |
|---|---:|---:|---:|---:|
| Femur | 3,806 | 7,568 | 7,624 | 0 / 20 | 71 / 102 (up to 4 edges) |
| Tibia | 116 | 231 | 232 | 0 / 0 | 2 / 102 (up to 1 edge) |

Every simulated result remained one face-connected component, but the merges introduced non-manifold edges in 71/102 femurs and 2/102 tibias; 33 femur cases also gained boundary edges. This does **not** make this a consistent SSM repair: the exact node-pair groups differ between subjects, and no pair is coincident in all 102. Applying the union of subject-specific merges to all subjects would merge nodes that are spatially distinct in some training cases, distort their coordinates/topology, and change anatomical boundaries that are not labeled in the files. Applying per-subject maps would yield different node counts and connectivity, breaking the shared correspondence needed by PCA. The local topology damage and correspondence risks make coordinate deduplication unsuitable as an automatic repair.

### B. Remove degenerate elements with one common mask

The intersection mask (element IDs exactly zero-area in **every** subject) is empty for both bones, so it removes nothing and leaves all subject-specific degenerate faces in place.

As a stress test, the union mask (any element ID zero-area in at least one subject) was then removed from **all** subjects. It removes 87,625/99,530 femur elements (88.04%) and 16,198/40,588 tibia elements (39.91%). Retained geometric surface area is only 17.65% median for femur (16.99–18.63%) and 64.40% median for tibia (63.55–66.08%). The remaining surfaces have 18,243 boundary edges and 2,315 face-connected components for femur; 15,512 boundary edges and 130 face-connected components for tibia, plus many isolated vertices. This common union mask is not anatomically defensible: it removes many elements that are nonzero-area in other subjects and fragments both surfaces. Full per-subject results are in `correction_simulations.json`.

### C. Preserve the registered coordinate geometry

Coordinate-only PCA does not calculate triangle area. With fixed, consistently ordered node coordinates, GPA/SVD remain numerically defined even when some coordinate triplets coincide. Duplicate points add repeated spatial samples and can change the weighting of GPA/PCA; since coincidence patterns vary by subject, the effect is not equivalent to one fixed duplicated landmark set. Coordinate PCA can therefore be mathematically valid without certifying that the face mesh is anatomically valid.

Downstream mesh operations do use faces. Rendering and normal calculations may skip collapsed facets or produce local artifacts. Surface projection, ray intersection, closest-point queries, and voxelization can be sensitive to zero-area or near-zero facets. Surface-area totals are unaffected by exact-zero faces themselves, but removal of them can open boundaries; volume remains an uncertain mesh quantity where geometric validity and self-intersection have not been certified. The provisional model’s mean is a useful illustration of the distinction: its mean mesh has no exactly zero-area faces and is connected/watertight, but positive faces approach 3.52×10⁻⁷ native units² (femur) and 2.56×10⁻⁵ (tibia). All retained single-mode plus/minus 3 sigma probes also had no exact-zero faces. Those numerically smooth PCA shapes do not certify the original training surfaces, combined-mode shapes, projected surfaces, or inferred anatomy. Per-mode calculations are in provisional_mode_geometry.json.

The existing SSM fit operates on corresponding coordinates and stores the reference faces; it does not itself require nonzero triangle area for SVD. The existing mesh validation reports degenerate faces as warnings but its `is_valid` Boolean does not fail solely on that warning. The existing mesh-cleaning path can merge vertices and remove degenerate faces, which would be subject-dependent here and could destroy the validated correspondence. The current DRR renderer voxelizes meshes, so the model’s downstream mesh geometry matters even when PCA succeeds numerically. No application code was changed and no reconstruction experiment was run.

## 5. Source files and STL comparison

The local INP and STL README files only say “Registered 3D Models are in Register Space.” The official dataset description identifies these as registered distal femur/proximal tibia surfaces, specifies the expected surface node/element counts, and describes the INP as nodes plus element connectivity. It does not explain coincident node coordinates or label them as intentional. No causal mechanism is documented, so none is inferred.

For three representative subjects per bone (low, median, and high exact-zero counts), STL facet geometry was compared with INP elements after rounding coordinates to the INP’s four decimal places and matching the triangle vertex sets independent of facet order. The complete facet multiset matched for all six samples, and each STL’s exact-zero facet count equaled the paired INP’s exact-zero element count. This indicates the STL export did not add zero-area facets in these samples; the collapsed geometry is already present in the registered geometry. The STL triangle soup does not carry the INP node-ID graph, so it cannot resolve the semantic role of coincident nodes.

## 6. Visual diagnostics

Four same-camera two-panel diagnostics were generated for median and high-degeneracy subjects: `femur_107536_duplicate_geometry.png`, `femur_197741_duplicate_geometry.png`, `tibia_101798_duplicate_geometry.png`, and `tibia_197741_duplicate_geometry.png`. Left panels show the original surface (red zero-area facets, orange duplicate coordinate locations); right panels show the exact-coordinate merge simulation with affected/collapsed facet locations in purple. Coincident locations are distributed across visible surface areas rather than isolated to one single patch. This visualization does not identify semantic anatomical regions.

## 7. Recommendation and unresolved questions

Keep the original registered coordinate/ID/connectivity datasets unchanged. Do not merge node coordinates, drop elements, or promote the provisional SSM files into the application. Coordinate-only PCA may remain a research candidate because the ID correspondence and registration evidence are strong, but any deployment needs mesh-specific acceptance criteria and tests of reconstructed surfaces, projection stability, and anatomical landmarks. The first scientific step should be to ask the dataset authors/registration maintainers whether the subject-dependent collapses are expected and whether there are higher-precision or pre-export registered meshes. If a repair is later authorized, preserve a reversible original-ID mapping and rerun correspondence, boundary, area, projection, and anatomical review before fitting final models.

Unresolved: why the duplicates arise in the registration pipeline; whether local disjoint element stars are intentional anatomical patches; whether vertex-link non-manifold configurations exist; whether additional coordinate precision or source meshes exist; whether geometric projection remains stable for the unmodified candidate mean/modes; and the registered coordinate frame’s physical units/axis convention.

## Supporting artifacts

- `degenerate_geometry_analysis.json` — cohort summary, exact-zero counts, per-subject summary stats, common-mask simulation.
- `correction_simulations.json` — node-pair consistency, approximate pairs, union-mask consequences, unused-node audit, representative STL/INP comparison.
- `degenerate_subjects/femur/*.json` and `degenerate_subjects/tibia/*.json` — per-subject duplicate groups, exact-zero element IDs/node IDs/causes, area diagnostics, and merge simulation.
- `*_duplicate_group_subject_frequency.csv`, `*_duplicate_node_pair_consistency.csv`, `*_degenerate_element_subject_frequency.csv`, `*_approximate_node_pairs_le_1e-3.csv` — explicit original-ID frequency and distance data.
- [University of Denver dataset documentation](https://digitalcommons.du.edu/anatomical_variation_knee/1/).
