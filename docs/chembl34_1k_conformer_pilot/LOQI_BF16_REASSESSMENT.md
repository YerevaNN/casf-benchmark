# LoQI BF16 reassessment

The 2026-11-30 reassessment is an experimental precision branch requested by the
user. The active million-attempt benchmark `10513` retains strict FP32 and its
sealed source/configuration. BF16 cannot be promoted on throughput or finite
coordinates alone.

## Historical evidence

H100 job `399367` completed sampling but failed at BF16-to-NumPy conversion:
`TypeError: Got unsupported ScalarType BFloat16`. The current adapter converts
coordinates to FP32 before transferring them to NumPy.

The corrected H100 retry `399399` completed 250/250 finite, distinct outputs for
the median 61-atom ligand at primary-workload index 11. Its end-to-end target
time was 13.5226 seconds (18.4876 conformers/s), compared with 17.5166 seconds
(14.2721 conformers/s) for the earlier eager FP32 run. These were separate
single-target runs with different source/driver provenance, so the approximately
30% rate difference is preliminary rather than a qualified production speedup.

Reopening and checksum-validating the saved coordinate shards reveals severe
geometric instability despite finite outputs:

| Metric | FP32 | BF16 |
| --- | ---: | ---: |
| Finite successful records | 250/250 | 250/250 |
| Extreme heavy-atom separation (>25 A) | 0/250 | 232/250 |
| Disconnected geometry | 0/250 | 239/250 |
| Severe nonbonded clash flag | 0/250 | 15/250 |
| Maximum absolute coordinate (A) | 7.1921 | 342.0 |
| Sampled mean pairwise RMSD (A) | 1.5986 | 128.7611 |

The large BF16 RMSD is numerical spread, not evidence of useful diversity.
Both historical shards also flag every bond-length/angle check under the current
reference ordering; those checks are not used to infer a BF16-specific change.
Extreme-distance and disconnected-geometry tests are invariant to atom ordering
and independently reject this blanket BF16 candidate.

Raw inputs on YSU:

- `data/chembl34_conformer_pilot/logs/h100_matrix_v2/loqi-ref512-max2048-reuse-eager-bf16-n250_399367.err`
- `data/chembl34_conformer_pilot/benchmarks/h100_matrix_v3/loqi-reuse-bf16-ref512-median-n250-c43/benchmark.json`
- `data/chembl34_conformer_pilot/benchmarks/h100_matrix_v3/loqi-reuse-bf16-ref512-median-n250-c43/shards/target_0011_rep_00`
- `data/chembl34_conformer_pilot/benchmarks/h100_matrix_v1/loqi-ref512-max2048-reuse-eager-fp32-n250/shards/target_0011_rep_00`

## Scoped retry

One B200 runs four candidates sequentially, each on 200 conformers for the frozen
100-ligand cohort's small/median/large atom-count quantiles: indexes 53, 75, and
14, containing 22, 48, and 135 atoms. Planned GPU runtime is 5--10 minutes with a
30-minute fail-safe, after job `10513` releases resources.

1. Eager FP32 control with all accepted structural optimizations.
2. Full-model BF16 autocast with the same current structural code, to reproduce
   or localize the historical failure.
3. BF16 in DiT node/edge feed-forward modules only.
4. BF16 in those feed-forward modules plus DiT feature/message, QKV, output,
   and edge projections.

The selective scopes preserve FP32 master weights, cast module outputs back to
FP32 at each feature boundary, and leave graph normalization, coordinate heads,
distance calculations, self-conditioning, and diffusion updates in FP32. This
is a hypothesis about numerical stability, not an assumption that quality passes.

Every candidate retains the frozen checkpoint, 25 steps, exact attempt indexes
and seeds, and raw output without minimization/filtering. Diagnostic failures
are recorded independently. The paired geometry/diversity gates must pass before
testing a candidate on the complete frozen 100-ligand panel; the small diagnostic
explicitly sets `promotion_allowed: false`.

All Firebird data, source, home, caches, logs, temporary files, and results remain
under `/mnt/fs2/casf-chembl34`, with failure before start below 30 GiB free.

## FP32-output matrix-product diagnostic

A second independent one-B200 diagnostic uses the same three ligands and 200
attempts each. It compares the FP32 control with one, three, or six BF16 matrix
products accumulated into FP32 outputs. Original FP32 weights remain unchanged;
nonpersistent BF16 weight components are cached for inference. Nonlinearities,
biases, residuals, geometry, and coordinate updates retain FP32. Reduced-precision
BF16 partial reductions are explicitly disabled for these candidates.

Two or three BF16 components represent each FP32 input and weight as a leading
part plus successive residuals. Three products retain the leading component
interactions; six retain all interactions through combined component degree two.
This trades extra tensor-core work for reduced input-rounding error. It is an
experimental approximation, not a claim of bitwise FP32 equivalence. The pinned
PyTorch 2.12 `torch.mm(..., out_dtype=torch.float32)` CUDA API supports this output
type; see its [documentation](https://docs.pytorch.org/docs/2.12/generated/torch.mm.html).

The CPU numerical reference (37x29 inputs, 23x29 weights, seed 73) measured relative
L2 errors versus native FP32 of 2.268e-3, 4.370e-6, and 1.067e-7 for one, three,
and six products respectively. This validates the decomposition only. B200 speed
and the conformer-quality gates remain required. Planned runtime is another
5--10 minutes on one GPU; it can run concurrently with the first diagnostic on
a different GPU after the million benchmark releases its allocation.

## Expanded invariant-feature scope

A third paired diagnostic extends the FP32-output one/three/six-product policies
to the EGNN's `h_projection` and `phi_message` in addition to the DiT feature
modules. Those EGNN modules operate on invariant scalar features; the
`coord_projection`, `phi_x`, `phi_x_cross`, normalization, geometric arithmetic,
and diffusion updates stay FP32. The same three ligands and 200 attempts each
provide an inexpensive rejection screen before any full-cohort trial. It uses
one B200 for approximately 5--10 minutes and can run beside the other diagnostics.

The fourth one-B200 diagnostic compares the compiled FP32 control against the
three expanded-feature FP32-output policies. Two repetitions separate initial
shape compilation from warm target generation. Expected runtime is 8--15 minutes
with a 30-minute fail-safe. The runner's immediate quality check is explicitly
repetition zero; both repetitions' raw shards and timing metrics are retained,
and the warm repetition requires its own independent audit before promotion.

## All dynamics Linear modules, FP32 activation state

The next diagnostic extends the compensated BF16 products to every `nn.Linear`
in the pinned dynamics module, including coordinate projection/head matrices.
Unlike blanket autocast, every matrix result, bias, nonlinearity, normalization,
coordinate tensor, and diffusion update stays FP32. It does not patch the
separate upstream self-conditioning model. Original FP32 parameters/checkpoint
state remain unchanged. This is still approximate arithmetic, not a strict-FP32
candidate or a promise of unchanged conformer quality.

Coordinate-head fusion is explicitly disabled in both control and candidates so
functional fused projections cannot silently bypass the declared precision scope.
Linear inputs preserve all leading batch/spatial dimensions by flattening only
for the product and restoring the output shape. CPU numerical tests cover 1D,
2D, and 3D inputs and verify unchanged parameter/checkpoint state. The paired
three-ligand test uses compiled FP32 and one/three/six-product policies, two
repetitions, approximately 8--15 minutes on one B200. It is a rejection screen;
the full 100-ligand paired quality gates remain mandatory for any promotion.

## Fused matrix-product primitive probe

Before integrating more kernel code into LoQI, a separate 2--5-minute one-B200
probe compares fused BF16x3/BF16x6 products against strict-FP32 Linear operations.
It uses pinned Triton 3.7's explicit dot input-precision modes, not a global
TF32 switch. Float32 inputs, weights, accumulator, bias, and output are retained;
the compiler emits the compensated BF16 tensor-core operations inside one kernel.
See the [Triton dot API](https://triton-lang.org/main/python-api/generated/triton.language.dot.html).

Both modes passed offline SM100 compilation with BF16 instructions and no TF32
instructions in the emitted PTX. This validates compilation only. The GPU probe
checks finite values and relative L2 error below 1e-5/1e-6, respectively, before
timing two tile layouts at five masking/node/complete-edge matrix sizes. It saves
all measurements and explicitly disallows promotion: no conformers are generated
by this primitive probe, so a conformer-quality result cannot be inferred.

GPU job `10520` completed the primitive probe in 35 seconds. All twenty numerical
checks passed. The 128x64 BF16x3 tile was 1.24--2.47x faster than native FP32 at
the four representative node/edge sizes, with relative L2 error around 4.4e-6;
the tiny masking case was slightly slower. BF16x6 was mostly slower, despite
errors below 3.0e-7. These are matrix rates, not conformer-generation rates.

The next two separate one-B200 diagnostics integrate only the promising fused
BF16x3 path, once in DiT feature modules and once across dynamics Linear modules.
Each has a paired compiled FP32 control, three ligands, 200 attempts, and two
repetitions (approximately 5--10 minutes). Configured minimum row count 1024
leaves small time/conditioning matrices in native FP32; this is a conservative
precision/performance boundary, not an asserted optimum. Large Linear inputs,
weights, biases, outputs, nonlinearities, coordinate state, and diffusion updates
retain FP32 storage. Only the compensated matrix arithmetic uses BF16 components.
The shared kernel remains opt-in and is imported only for this explicit policy.
