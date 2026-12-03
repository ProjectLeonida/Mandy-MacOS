# gta6rt_shaderc_msl: status

Offline Route A toolchain: translated SPIR-V corpus (`spike/s2-make-game/work/shaders/spirv`, read only) to
content-addressed Metal libraries plus a manifest the backend loads (`include/gta6rt_shaderc_msl/catalog.h`).
Host: M4 Pro, macOS 27.0.1, Metal compiler 32023.922 (`metal -c`), Homebrew `spirv-cross` 1.4.363.0 (arm64), Python 3.9
(system) for the tools. All shader tools ran as native arm64; the Metal tests ran as arm64 (the warm-up archive tool
also as x86_64 under Rosetta). Numbers are measured in this module unless a spike is named. The machine was shared
with other workers (load average 10-42 during this round); all timings below are loaded timings.

## Round 15, speckle / correctness worker (2026-11-27 14:00-16:45): the speckle is two faults that both come before lighting — (A) the G-buffer fixup kernel `lib_cs_01107` re-encodes pixels whose stencil it misreads (1/16 of every surface, the sea, whole objects), (B) single-pixel sun-shadow drop-outs; refusing 01107 removes (A) (dots -35..-40%, turquoise sea, no horizon stripe) but blackens the true 2-G-buffer objects, so the fix belongs to the stencil plane on Metal (request filed); the four translator gaps are implemented and proven offline, none default

Tree `port/build/speckle-x86_64` (binary `gta6rt.play1241` = the canonical 12:41 build, the same binary in every world
run; private run dir; launcher `run_world.sh` / `ab_run.sh` under the post-panic rules: slot + tmem probe lock, cap
14,848 / 13,312 with a heavy job, `GTA6RT_METAL_CB_ABORT_MS=2000`, first-GPU-error stop, 4 Hz wired stop 9,728 MiB,
machine guard 15,360, gpuEvent count after each run and probe). Tools (new, mine): `tools/speckle_msl.py` (overlay
rows, census, `--safe-math`), `tools/speckle_dots.py` (dot counter on scene-probe raws), probes `tools/speckle_atomic64.mm`,
`speckle_early.mm`, `speckle_lod.mm` (binaries `build/speckle-x86_64/probe/gta6rt_speckle_*`, run through
`tmem_slot.sh`); fork module `shaders_vk/translator-fork/tools/speckle_fix.py` + hooks in `rdna2spirv.py` behind
`--image-atomic64`, `--cs-implicit-lod`, `--mesh-index-clamp` (`ORIGIN.md`). M = measured, I = inferred. Machine shared
with four workers all along (load 4-11; their title runs, builds); my world runs often backed off on collisions.
No shared source edited; nothing default; 0 failed command buffers in every run; gpuEvent-gta6rt 9 -> 10 during the
round, the new report `gpuEvent-gta6rt_wrounds_p-2026-11-27-154134.ips` is the wave-rounds worker's probe, none mine.

### 1. Where the dots come from (M unless marked)

Method: scene-probe raws of one world frame (`GTA6RT_METAL_SCENE_RAW=1`: G-buffer targets at the upscaler, render targets
after named passes, the composite = the upscaler's colour input at render resolution), `speckle_dots.py` (a texel
darker than 0.25 x the median of its 8 neighbours while the second-darkest neighbour is not dark), G-buffer signatures
per pixel. Earlier this round (spk-a..e, 14:42 note): single render-resolution texels, at the same positions frame to
frame, already in the lit colour after TiledLighting, not made by MetalFX; no x/y period 2..16 and no checkerboard
parity ((x+y) even 536 / odd 498 in the left-house roof box).

On the roof in spk-f4 frame 20 (box 450..540 x 218..245, 2,430 texels, 112 dark dots) there are two kinds:

- **(A) 51 dots are G-buffer corruption with one signature, "material 5", at the roof's own depth.** The roof writes RT0
  alpha 0 and RT3 (112, 0, 173, 3); 176 isolated roof pixels hold RT0 alpha 5 (= 5/255), RT3 (128, 0, 255, 255), RT2
  rgb 24, RT1 red 0, with the roof's albedo and depth (119 of 176 within 0.1% of the neighbours' depth). Over the lower
  frame such pixels are 4-8% of every surface (80x60 blocks), up to 44-68% in a few blocks.
  **Writer: `library/lib_cs_01107` = `deferred_to_gbuffer_fill:CS_2GBufFixupAndClearTemp`** (velocity twin `01108`): for
  each pixel it loads the stencil (`image_load dmask:0x2` of the T# at table +0x40), and where `stencil & 0x17 == 3`
  (the console's compact "2-G-buffer" pixels) it re-encodes the G-buffer and writes alpha 5/255
  (`v_cndmask_b32 v19, 0, 0x3ca0a0a1`); it is the only world kernel with that test. A random byte passes it with
  probability 1/16 = 6.25%, the background density measured. spk-h4 (no change; RTs dumped right after the main G-buffer
  pass `%PS_DeferredTextured_942fcba4~9`, which follows 01107 in the frame): 52,076 material-5 pixels, and in the
  lower-left sea, which no G-buffer draw had touched yet, RT0 is non-zero **only** at material-5 pixels, 5-6% of them.
- **(B) 61 dots have a G-buffer identical to their neighbours** (all RTs within 8 of both horizontal neighbours, same
  depth): sky-lit only, colour ~(1.8, 3.1, 5.5) against ~10x that around them, i.e. the sun term is 0: single-pixel
  drop-outs in the shadow mask. 655 such dots frame-wide, no position pattern (x%8, y%8, (x%2, y%2) flat). The frame's
  shadow-mask chain: `02016` GenerateShadowMasks_HairOnly, `02017` GenerateShadowMasks_Checkerboard_NoHair (wave32),
  `21482` TraceShadowRays_Checkerboard (wave32, `image_bvh_intersect_ray`), `02028` DenoiseShadowMaskLDSPacked, `03008`
  ShadowMaskPrune. Two of them read the same per-pixel stencil class before shading (`02017`: `(s & 7) == 4`; `21482`:
  `(s & 7) == 5`, `(s & 3) == 1`), so a misread stencil also explains (B) (I). Not the cause of (B), as far as one run
  each shows: refusing the RT tracer `21482` (spk-h1, roof dots remain) and compiling the 9 shadow-chain kernels
  without fast math (spk-h3, roof still speckled; the store compiles with Metal's default fast math).

### 2. The fixup kernel refused (spk-h6: `GTA6RT_METAL_REFUSE_CS=library/lib_cs_01107,library/lib_cs_01108`, same binary and launcher as spk-g0)

- Dots (composite, frames 15 / 20): whole frame 0.41% / 0.39% against 0.63% / 0.60% in g0; left-house roof box 2.7% /
  2.9% against 4.9% / 4.7%: -35..-40%, the size of kind (A) on the f4 roof (51 of 112). Kind (B) stays.
- Same view (camera a few frames apart): the sea is turquoise instead of flat white-grey, the magenta stripe at the
  horizon is gone, the left house's walls are white instead of black — and the right house, light blue in g0 (and in
  f0/f4/g6), is black. So 01107 does needed work on true 2-G-buffer objects (the right house) and corrupts the rest (the
  left house, the sea, 1/16 of every surface): the stencil it reads is right in some places and wrong in others.
  **Refusing the kernel is a diagnostic, not a fix.** PNGs (keep):
  `port/build/speckle-x86_64/evidence/fixup-refused-composite-g0-vs-h6.png`
  (render-resolution composites of frame 15, g0 left, h6 right; still wrong on the right: the black right house, kind
  (B) dots, the dark blocks of the visible-faults list) and
  `port/build/speckle-x86_64/evidence/fixup-refused-presented-g0-vs-h6.png` (presented
  frames of both runs; the camera is further along in h6).
- Why the stencil is misread (M: every world run's log): "Xbox depth/stencil UAV planes are not implemented on Metal;
  format 19 / 45 / 53" and "a title-placed depth-stencil texture is made without unordered access; format 53 / 19 / 118
  / 39": the title's depth-stencil targets (R32G8X24 family = DXGI 19, the D32S8 the frame uses) are created with
  unordered access on the console, and the Metal layer makes them without (`Resource::enable_depth_stencil_uav` returns
  E_NOTIMPL; the Vulkan path has a provider). 01107's descriptors, captured in the world (spk-h5,
  `GTA6RT_METAL_CS_CAPTURE`, decoded with `tools/speckle_capt.py`; `build/speckle-x86_64/evidence/lib_cs_01107-tsharps.txt`):
  table +0x20 = the depth, T# format 146 (X24_8_32_FLOAT), dst_sel (X,0,0,1); table +0x40 = **the stencil, T# format 5
  (8_UINT), dst_sel (0,X,0,1), 1280x720, at the same address 0x108231800**. In the code (which path this T# takes is not
  logged, I): the Metal layer has a stencil view only for D3D12 SRVs (plane 1, G channel); a title T# goes through
  `bind_title_image`, which refuses depth/stencil formats and views of another element size, and T#s with no image get
  a texture over their title memory (`make_orphan_textures`, `dxgi_of_gfx10(5)` = R8_UINT).
  I: the stencil byte 01107 reads is not the Metal depth texture's stencil (which the layer's draws write) but bytes the
  GPU does not keep current, coherent in some regions and noise in others, as measured. About 256 world shaders (243
  PS, 12 CS) test bit fields of such a `.y` read (`dmask:0x2`, then `and`/`bfe`), most of them likely this stencil (I).
  Request to the device-shim owner filed (requests file, this round).

### 3. The four translator gaps

| fix | offline proof (M) | world shaders touched (census, `speckle_msl.py census`) | rows (not default) | in the world (same binary) |
|---|---|---|---|---|
| (a) exact 64-bit image atomics (fork `--image-atomic64` -> MSL pass `atomic64_texture`: `texture2d<ulong>::atomic_max/min` on the same RG32Uint descriptor, high dword decides; only found descriptors of format 32_32_UINT) | native 64-bit texture atomics on this GPU: compute (direct and argument table) and fragment (argument table), with and without `MTLTextureUsageShaderAtomic`: 0 of 65,536 texels differ from the exact 64-bit max (a low-dword max picks another key in 64,523) — `probe/atomic64.out` | 4 kernels with two-VGPR image atomics: alpha prepasses `!PS_AlphaPrepass_26a320a2~17`, `eb34a03f~33`, `CS_VisHair` (`lib_cs_02228`), and `lib_cs_03408` (3D, not lowered) | `a64` 3 rows (`a64ps` 2 PS, `a64cs` 1), 3 pipelines prebuilt | no verdict: spk-f3 (3 rows) had the broken scene state (section 4), spk-g5 (2 PS rows) never left game state 2 (200 s watchdog). Today the keys go to the 1x1 r32ui fallback (an RG32Uint UAV has no r32ui view): hair visibility / alpha-velocity keys are never written on Metal. Not the speckle (the alpha prepass runs after lighting). |
| (b) early fragment tests (MSL pass `early_fragment_tests` on PS rows whose FSSM `DB_SHADER_CONTROL` has DEPTH_BEFORE_SHADER, bit 12, and no Z export) | stencil and depth tests with a UAV-writing fragment function: without the attribute the UAV is written at 262,144 of 262,144 pixels (131,072 where the test fails), with it at the 131,072 passing ones — `probe/early.out` | 393 PS have the bit without Z export; 148 write UAVs (121 TiledWeathering, 6 TexturedDeferred, the alpha prepasses, water/mirror/portal resolves, ...), only those can change; 14 of the 148 also KILL_ENABLE | `ed` 150 rows (283 pipelines), split `edw` 128 (TiledWeathering) / `edo` 22 | spk-f1 (all 150): a magenta band over water and horizon (harmful; an `edo` row, I); spk-f4 (`edw`): no band, dots unchanged; spk-g4 (`edw`): broken scene state. **Not proposed**; TiledWeathering is not the speckle source (skipping it, spk-f2, leaves the dots). |
| (c) implicit-LOD samples in compute (fork `--cs-implicit-lod`: coarse quad gradients lane1-lane0 / lane2-lane0, x 2^bias, instead of LOD 0) | `speckle_lod.mm` (lanes 4k..4k+3 = one 2x2 quad, against a fragment shader's implicit LOD, 256x256, nearest mips): affine maps, biases 0 / +1 / -1.5: 0 of 65,536 pixels differ (coarse and fine); quadratic maps: 11-27% differ by exactly one level, 0 by more, coarse within 0.5% of fine (Metal's gradient path rounds LOD near level boundaries differently from its implicit path); LOD 0 (the store) differs at 99.8-100% — `probe/lod.out` | 303 compute kernels, 763 implicit-LOD sample instructions; 282 are `CS_RaytracingResolve` material kernels (lanes are rays, left at LOD 0); 21 others | `lod` 21 rows (indirect_light_probes x7, ProjDecalResolve 03136/03137, DummyResolve, ...), 21 pipelines | spk-g6: roof dots 2.7-3.1% vs 4.5-4.9% (g0), frame 0.49-0.69% vs 0.59-0.63%, but trees had streamed in (other scene state): no verdict. |
| (d) mesh primitive index clamp (fork `--mesh-index-clamp`: three indices clamped below the vertex count; no vertices, no primitives) | mesh probe on `_MS_VS_TransformD_c5fd36bb~23`, 2,048 groups, zero and foliage inputs: 0 differing output words, time within noise — `mclamp.log` | every hw mesh epilogue: 404 world mesh shaders | none (it changes nothing on in-range data; build only with a fault to fix) | none |

### 4. World runs (all the canonical 12:41 binary, tiers `pc7/arch-world:speckle-x86_64/arch`, my overlay before the 7 defaults)

| run | change | ended | dots, whole frame / roof box | note |
|---|---|---|---|---|
| spk-f0 | none | footprint cap 13,312 (heavy job) | 0.47% / 4.46% | f reference |
| spk-f1 | `ed` 150 early-depth rows | cap | 1.33% / 3.37% | magenta band over water/horizon |
| spk-f2 | skip TiledWeathering (diag.) | cap | 0.58% / 4.56% | dots unchanged |
| spk-f3 | `a64` 3 rows | cap 14,848 | 0.07% / 0.06% | broken scene state: not comparable |
| spk-f4 | `edw` 128 rows | cap | 0.77% / 3.58% | G-buffer raws: section 1 |
| spk-g0 | none | wired 9,734 | 0.59-0.63% / 4.5-4.9% (frames 15-30) | g/h reference |
| spk-g4 | `edw` | wired | 0.05-0.09% / 0.01-0.08% | broken scene state |
| spk-g5 | `a64ps` 2 rows | 200 s watchdog | - | never left game state 2 |
| spk-g6 | `lod` 21 rows | wired | 0.49-0.69% / 2.7-3.1% | other scene state (trees) |
| spk-h1 | refuse `lib_cs_21482` (diag.) | cap | 0.20-0.22% / 2.4-2.6% | very different exposure; roof dots remain |
| spk-h4 | none; RTs after the main G-buffer pass | wired | - | broken scene state; material-5 evidence |
| spk-h6 | refuse `01107`/`01108` (diag.) | wired | 0.39-0.41% / 2.7-2.9% | section 2 |
| spk-h5 | refuse the hair resolve (`01238`-`01246`, diag.) + capture of 01107 | footprint cap 14,848 before the world (the capture's 152 MiB) | - | capture: section 2 |
| spk-h3 | `smsafe` 9 shadow-chain rows (`01090` `01094` `02011` `02016` `02017` `02021` `02028` `03008` `21482`), `-fno-fast-math` (diag.) | wired 9,786 | 0.22% / 3.0% (frame 15), 0.36% / 3.1% (20) | roof still speckled; a tree covers part of the box (as in g6) and the right of the frame is washed out: no clear effect, fast math is not shown to cause (B) |

**Broken scene state (for the lead / visible-faults worker):** in 3 of the 11 f/g/h runs that reached the world (f3, g4,
h4; h4 had no change at all; same binary) the frame at world+5..15 s is another state: most of the houses and props are missing from the
G-buffer (RT0 27% covered after the main G-buffer pass in h4 against ~75% otherwise), the sea/sky reflection fills the
frame, a magenta stripe at the horizon. One run per variant cannot be compared while this happens; it is not caused by
any of my rows.

### 5. Deliverables, commands, what is not done

- Fork flags (off unless given; only under `--wave64-emulate`; without them the fork writes the corpus byte for byte):
  `--image-atomic64`, `--cs-implicit-lod`, `--mesh-index-clamp`. MSL passes (`speckle_msl.py`): `atomic64_texture`
  (refuses a library with a marker left), `early_fragment_tests` (refuses a depth output), `--safe-math` (diagnostic,
  `-fno-fast-math`). `speckle_msl.py rows OUT NAME... [--spv FORK_SPV_DIR] [--atomic64] [--early-depth] [--cs-lod]
  [--mesh-clamp] [--safe-math]`; `speckle_msl.py census`.
- Overlays (none default; pipelines in `build/speckle-x86_64/arch`, listed after `pc7/arch-world` in
  `GTA6RT_METAL_ARCHIVE_TIERS`; catalogs `catalog-*.tsv`, manifests `prebuild-*.manifest.txt`): `a64` 3, `a64ps` 2,
  `a64cs` 1, `a64ed` 2, `ed` 150, `edw` 128, `edo` 22, `lod` 21, `smsafe` 9, `all` 173.
- A/B: `build/speckle-x86_64/ab_run.sh NAME OVERLAY|- [ENV=...]` (same binary, overlay first, composite raws of frames
  15/20(/25/30), upscaler probe); numbers: `cmp_multi.sh RUN...`.
- Not done: no fix for (A)/(B) in my files (the stencil plane is the layer's: request filed); no world verdict for
  (a)-(c) (single runs, broken scene state); no rows for (d); the edo row that makes the magenta band in f1 is not
  isolated.

## Round 15, wave-rounds worker (2026-11-27 14:05-16:05): exchange census by cause; read-alone/uniform first-lane reads, gated and fall-through votes, in-half shuffles and SGPR spill lanes in the fork; 19 mesh rows bit-identical offline; in the world the 19 rows take 25-26% off their geometry (the round-14 rows and mine alike: my increment is not measurable there); the round-14 boot stalls were not the rows; pairwise rendezvous terminates but costs 2x a barrier (not used); console-heap T# table specified, shader side behind a flag

Tree `port/build/wrounds-x86_64` (binary `gta6rt` = `gta6rt.play1241`, the canonical 12:41 build, the same binary in every
world run below), fork module `shaders_vk/translator-fork/tools/wround_halves.py` (+ `wround_census.py`), tools
`shaderc_msl/tools/wrounds*.py`, `wrounds_meet.mm`, `wrounds_lanemap.mm`. No shared source edited, nothing default.
M = measured, I = inferred. This round was worked by two sessions of this worker (the first ended at ~15:30 with its
batches still queued; the second collected them). Load 4-8 at every run start; other workers' world runs, builds and
probes shared the machine all along.

**Safety.** World runs wr-a..wr-d (one at a time, slot + probe lock, hidden window, no audio, private run dir and saves,
cap 14,848 with no heavy job else 13,312, `GTA6RT_METAL_CB_ABORT_MS=2000`, fault_stop, 4 Hz wired stop 9,728 MiB, machine
guard wired + compressor 15,360 MiB added at 15:40): 0 failed command buffers, 0 GPU page faults. **One offline GPU
error:** gpuEvent-gta6rt_wrounds_p 15:41:34 (count 9 -> 10), `kIOGPUCommandBufferCallbackErrorHang` in a mesh probe job
of the **shipped** row of `2MS_VS_TransformTerrainNormalTint_e74ae427_Wrapped~11` (corpus translation + mspeed passes,
not a fork variant) on the foliage input `fol_a` (a heap built for another shader); the job was not repeated and that
shader/input pair is excluded from my batches. No gpuEvent after it (10 before and after wr-c, wr-d and every later probe).

### 1. Census: exchange points by cause, weighted by measured frame cost (M, static; `wrounds_census_sum.py`)

Every exchange the fork's emulation emits (a scheduler round, or an inline barrier in structured code), counted per
instruction and emulation path by `translator-fork/tools/wround_census.py` (wraps the translator's `main`, output
unchanged) over the world's 404 mesh shaders (the mspeed list) and the 54 compute kernels of
`build/cspeed-x86_64/notes/cs-b-table.md`. Cells: static points / frame ms attributed (each shader's measured ms a frame
split by its share of points; mesh: geometry ms a frame of the single-pipeline segments in wr-a, defaults, 15 windows;
compute: the cs-b table's ms a frame, per-dispatch timer, so inflated). Pixel shaders: no emulated rounds (round 14).

| set (flags) | rfl | readlane | exec/vcc branch votes | SCC votes, masks as data | ds_swizzle | DPP | permlane(x)16 | memory-order rounds | s_barrier | all |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mesh, corpus | 3,517 / 16.6 | 2 / 0.0 | 4,415 / 20.3 | 44 / 0.5 | 165 / 0.0 | 4 / 0.0 | 2 / 0.0 | - | 808 / 1.7 | 8,957 / 39.0 |
| mesh, fold + tail (sstruct) | 2,883 / 8.4 | 2 | 4,237 / 27.7 | 44 / 0.9 | 165 | 4 | 2 | - | 808 / 2.0 | 8,145 / 39.0 |
| mesh, + `--uniform-votes` (sstruct) | 1,361 / 4.9 | 2 | 3,886 / 30.6 | 44 / 1.0 | 165 | 4 | 2 | - | 808 / 2.6 | 6,272 / 39.0 |
| mesh, + `--wave-rounds --half-shuffle` | 1,049 / 4.8 | 2 | 2,539 / 29.3 | 44 / 1.4 | - | - | - | - | 808 / 3.5 | 4,442 / 39.0 |
| compute, corpus = fold + tail | 296 / 3.3 | 597 / 16.0 | 663 / 18.8 | 111 / 5.1 | - | 144 / 3.3 | 66 / 1.5 | 271 / 13.1 | 31 / 1.3 | 2,180 / 62.4 |
| compute, + `--wave-rounds --half-shuffle` | 271 / 2.6 | 597 / 18.1 | 534 / 16.7 | 106 / 3.6 | - | - | - | 300 / 19.5 | 31 / 1.8 | 1,840 / 62.4 |
| compute, + `--spill-lanes` (new) | 271 / 3.0 | **279** / 12.8 | 534 / 21.0 | 106 / 4.0 | - | - | - | 300 / 19.7 | 31 / 1.8 | **1,522** / 62.4 |

- Mesh: the cost is first-lane reads and branch votes; DPP / swizzle / bpermute / permlane are rare and sit in cheap
  shaders (165 swizzle points, 0.0 ms). The 808 s_barrier points are the epilogue's 2 per shader. What is left after
  every flag is branch votes (2,539): the fall-through rule's refusals in the top four shaders (foliage~8, c5fd36bb~153,
  9e3a1555~50, a14f0f80~30) are **"exec-may-widen" 10-19 each** (EXEC restored inside the region from a saved mask the
  analysis cannot bound by the head's EXEC), side effects (`exp`, `s_sendmsg`, `s_setreg`) 3-4, SCC live at the skip 2.
- Compute: the cascade-shadow tile kernels 00977 / 00974 (16.3 + 4.2 ms a frame) are 63% / 59% `v_readlane`, all but 4
  of them **SGPR spills** (`v_writelane v78/v79, sN, k` ... `v_readlane sN, v78, k`): one exchange per reload.
- Dynamic counts (rounds a group actually runs, `wrounds_dyn.py`): usable for scheduler code only; the structured code
  of the fold+tail variants runs its exchanges as inline barriers the trace does not see (4 outer rounds), so no
  dynamic table.
- The world's mesh programs use a mask's bit count once (`s_bcnt1_i32_b64` as data, 1 point in 404 shaders): the
  bit-count rule was not worth building.

### 2. Rules in the fork (each off unless its flag is given; only under `--wave64-emulate`, whole-wave groups)

- `--wave-rounds` (first session): (a) **read alone**: `v_readfirstlane` of a VGPR every active lane holds alike
  (forward dataflow: written by VALU from scalars, constants and such VGPRs, EXEC only narrowed since) reads the lane's
  own value; the scalars derived from it are tracked and the rule is refused when one reaches a branch, EXEC, M0, a
  scalar store, a lane index or is live where EXEC may widen; scalar loads addressed through it load in active lanes
  only. (b) **gated votes**: LLVM's uniform branches in divergent code (`s_cselect_b64 sX, exec, 0`; `vcc = exec & sX`;
  `s_cbranch_vccz/execz`) take the SCC gate (one value per wave) instead of an EXEC/VCC vote when EXEC is proven
  non-zero. (c) **execz fall-through**: an `s_cbranch_execz` whose skipped region (post-dominated by the target) has no
  side effect (store, atomic, LDS append, export, sendmsg, barrier, setreg...), writes nothing live at the target,
  never widens EXEC and has no loop that could wait for a lane runs the region with EXEC possibly 0 (every lane
  write masked): no vote. (d) own-bit vcc branches inside folded regions. Uniform-by-proof reads (`wave_uniform.py`,
  sstruct's `--uniform-votes`: root parameters, SALU, alike-operand VALU, whole-wave phis, constant-table loads by a
  fixed-point analysis) are taken through the same `UNIFORM_IDS`.
- `--half-shuffle` (first session): DPP16 rows / quad_perm / DPP8, `ds_swizzle` (bit mask and quad modes keep bit 5),
  `ds_bpermute` (the translator's semantics: each 32-lane half permutes alone, RDNA2 ISA 10.4.4), `v_permlane16` /
  `v_permlanex16` become `simd_shuffle` with the source lane & 31: no round. **Probe** (`wrounds_lanemap.mm`, M): in a
  mesh function (4,096 groups x 128) and a kernel (4,096 x 256) thread i is lane i % 32 of SIMD group i / 32 (0 errors),
  and `simd_shuffle` / `simd_ballot` read the named lane for every source pattern of those ops with random EXEC
  patterns: 0 errors in 1.34 G (kernel) and 671 M (mesh) checks.
- **`--spill-lanes` (new, this session; `park_spills`)**: a VGPR that only `v_writelane` / `v_readlane` with an
  immediate lane touch (no vector operand use, below any `v_movrel*` reach) is a set of independent lane slots; a slot
  whose writes are SGPRs or constants that are no lane mask (masks keep leonida's parked-mask path) is kept as a parked
  SGPR in every invocation, which is exactly the value the emulation fetched from that lane's invocation (writelane
  ignores EXEC; all invocations of a wave run the same scalar program). Reuses leonida's `w64_scalar_spills` path
  (graphics-only until now). M: 00977 366 -> 110 exchange points, 00974 311 -> 132, 01970 86 -> 16, 01969 50 -> 13; the
  other 50 kernels translate byte for byte as without the flag, the 404 mesh shaders keep the same exchange census;
  spirv-val passes on the 4 changed kernels. **Not
  verified on data:** no input exists that makes these kernels write (round 13/14: A writes 0 words on the GPU-time
  captures and on random inputs), so **no compute rows**.
- Not built: reduction-sequence recognition into one `simd_*` reduction + one cross-SIMD combine (the DPP steps
  already cost no round under `--half-shuffle`; the cross-half step left is one `v_readlane 31/63` exchange; mesh has 4
  DPP points), the bit-count-only rule (1 point).

### 3. Pairwise rendezvous instead of the workgroup barrier (M, `wrounds_meet.mm`, idle-ish GPU, best of 3, 64 rounds)

The two SIMD groups of one emulated wave publish their 32 words and spin on each other's epoch word (twice a round:
data, then "read done"); every spin bounded and counted.
- **Terminates:** 0 failed waits, 0 data errors for 64, 256, 1,024, 4,096, 16,384 and 65,536 groups at 64, 128 and 256
  threads a group. A lane waiting on a lane of its own SIMD group (`meet_self`) never finishes: 128 of 128 SIMD groups
  hit the cap, as the reference said.
- **Cost:** 2.6-2.8 ns a round a group (128 threads, 1,024-65,536 groups) against 1.2-1.3 ns for two threadgroup
  barriers (64 threads: 1.3-6.8 vs 0.6-3.2; 256 threads: 5.2-5.4 vs 2.4-2.5): **about 2x a barrier when both waves
  arrive together.** It could only pay where the two waves of a group take paths of very different length between
  exchanges; not measured. **Not used** (no translator change).

### 4. Console-heap T# lookups by index (`--heap-tindex`, off; request to the bindless owner 14:45 in `run/requests/d3d12_metal.md`)

- Table (layer side, not built): one per descriptor-table generation, after the hash slots in the binding-2 buffer:
  header at word `H = 1 + (M + 1) * 10` = magic `0x31585448`, heap console VA lo/hi, slot count N (heap bytes / 32),
  word offset T; entry s at `T + 9 s` = the 8 T# words bound for heap bytes `[32 s, 32 s + 32)` + bindless index
  (0 = none). The shader compares all 8 words, so a stale or torn entry can only miss (then the FNV probe).
- Shader side (fork, M): foliage~8 fold+tail with and without the flag on `fol_a_tix` (fol_a + a header and a slot table):
  **0 words differ; 1.51 -> 1.59 us a group (+5%)**, i.e. the cost of the header check on the miss path. **The hit path
  is not exercised:** fol_a's bindless table is empty and its T# slots are zero, so 0 heap slots hold a key; a hit
  input (T# words at the traced T# addresses + the same words as table keys) is the next step, and the flag must stay
  off until a layer publishes the table (the shader reads the header unconditionally).
- Inferred value: lookups are ~19% of the foliage probe path (round 12); 88 of foliage~8's 132 lookups are loads from
  the heap block.

### 5. The 19 mesh rows, class by class (offline A/B, then the world)

Rows: the shaders of the round-14 overlay, rebuilt from the fork with `--wave-rounds --half-shuffle` on top of the
sstruct variant chosen per shader (f = `--fold-waterfalls`, t = `--barrier-tail`; the 9e3a1555 skin family and the
a14f0f80 / 04fe460e / 65459485 shadows keep no tail, as in round 14), store recipe + private outputs + the mspeed passes
with `chain_segments_all`. Libraries `build/wrounds-x86_64/ms-ftw/cas`, `ms-fw/cas`; overlays `mesh/overlay.tsv` (all 19)
and per class `mesh-foliage/` (3), `mesh-shadows/` (4), `mesh-skin/` (6), `mesh-transformd/` (6); pipelines (135, 0
refused) in `build/wrounds-x86_64/arch`.

**Offline (M, `mspeed_probe` through `tmem_slot.sh`, 2,048 groups, best of 5, A = the shipped mspeed row as the mean of
an early and a late copy, sstruct = the round-14 row's variant, B1 = mine).** Inputs are the mesh-speed worker's
synthetic heaps (`zero`: the longest path; `fol_a`: structured, ~64 vertices a group): no mesh capture exists, so
"captured inputs" means these. Every output word (positions, attributes, indices, cull flags, sizes) compared: **0
words differ in all 38 shader x input pairs**, and each B1 library is the exact overlay library (content keys checked).

| mesh shader | variant (B1) | cases A / sstruct / B1 | zero: A / sstruct / B1 (us a group) | fol_a: A / sstruct / B1 | words differ |
|---|---|---|---|---|---|
| `'MSR_VS_TransformSkinD_1778b45a_Wrapped~1` | f+t+w+h | 103 / 85 / 71 | 1.61 / 1.31 (-19%) / 1.24 (-23%) | 1.80 / 1.48 (-18%) / 1.40 (-22%) | 0 |
| `(MSNC_VS_TransformSkinD_9e3a1555_Wrapped~46` | f+w+h | 193 / 154 / 129 | 2.93 / 2.61 (-11%) / 2.58 (-12%) | 1.61 / 1.56 (-3%) / 1.52 (-6%) | 0 |
| `(MSNC_VS_TransformSkinD_9e3a1555_Wrapped~50` | f+w | 331 / 253 / 214 | 3.62 / 3.33 (-8%) / 3.26 (-10%) | 2.04 / 2.10 (+3%) / 2.01 (-1%) | 0 |
| `(MSNC_VS_TransformSkinD_9e3a1555_Wrapped~52` | f+w+h | 331 / 253 / 214 | 3.74 / 3.32 (-11%) / 3.24 (-13%) | 2.13 / 2.17 (+2%) / 2.07 (-3%) | 0 |
| `)MSNC_VS_LinearDepthSkin_1b4b70ba_Wrapped~2` | f+t+w+h | 224 / 140 / 121 | 4.75 / 3.06 (-36%) / 3.07 (-35%) | 1.42 / 1.03 (-27%) / 0.96 (-32%) | 0 |
| `)MSNC_VS_LinearDepthSkin_f1f2249c_Wrapped~48` | f+t+w+h | 201 / 138 / 119 | 2.82 / 2.05 (-27%) / 2.10 (-26%) | 1.49 / 1.03 (-31%) / 0.96 (-35%) | 0 |
| `+MS_VS_PropFoliageDeferred_7cf79608_Wrapped~8` | f+t+w | 382 / 235 / 191 | 6.02 / 3.88 (-35%) / 3.81 (-37%) | 2.01 / 1.52 (-24%) / 1.44 (-28%) | 0 |
| `1MSNC_VS_PropFoliageSkinDeferred_4352f5e1_Wrapped~3` | f+t+w+h | 375 / 228 / 193 | 6.86 / 4.44 (-35%) / 4.37 (-36%) | 2.66 / 2.02 (-24%) / 1.97 (-26%) | 0 |
| `1MSNC_VS_PropFoliageSkinDeferred_4352f5e1_Wrapped~8` | f+t+w+h | 375 / 228 / 193 | 6.21 / 4.16 (-33%) / 4.10 (-34%) | 2.29 / 1.80 (-21%) / 1.80 (-21%) | 0 |
| `2MS_VS_CascadeShadows_drawTexture_04fe460e_Wrapped~31` | f+w+h | 221 / 161 / 133 | 3.08 / 2.33 (-24%) / 2.20 (-28%) | 1.14 / 1.11 (-3%) / 1.02 (-11%) | 0 |
| `2MS_VS_CascadeShadows_drawTexture_65459485_Wrapped~48` | f+w+h | 199 / 160 / 131 | 3.60 / 3.04 (-16%) / 3.01 (-17%) | 1.10 / 1.10 (+0%) / 1.00 (-9%) | 0 |
| `;MSNC_VS_CascadeShadows_drawskinnedTexture_a14f0f80_Wrapped~30` | f+w+h | 214 / 154 / 129 | 3.83 / 3.45 (-10%) / 3.27 (-15%) | 1.29 / 1.29 (-0%) / 1.20 (-7%) | 0 |
| `;MSNC_VS_CascadeShadows_drawskinnedTexture_a14f0f80_Wrapped~41` | f+w+h | 192 / 153 / 128 | 3.67 / 3.19 (-13%) / 3.04 (-17%) | 1.21 / 1.23 (+2%) / 1.17 (-3%) | 0 |
| `_MS_VS_TransformD_c5fd36bb_Wrapped` | f+t+w+h | 62 / 41 / 26 | 1.18 / 1.01 (-14%) / 0.80 (-32%) | 1.15 / 0.83 (-28%) / 0.67 (-42%) | 0 |
| `_MS_VS_TransformD_c5fd36bb_Wrapped~149` | f+t+w+h | 195 / 133 / 107 | 2.95 / 2.19 (-26%) / 2.20 (-25%) | 1.54 / 1.24 (-19%) / 1.18 (-23%) | 0 |
| `_MS_VS_TransformD_c5fd36bb_Wrapped~151` | f+t+w+h | 386 / 247 / 199 | 6.18 / 4.27 (-31%) / 4.24 (-31%) | 2.18 / 1.79 (-18%) / 1.71 (-22%) | 0 |
| `_MS_VS_TransformD_c5fd36bb_Wrapped~153` | f+t+w+h | 332 / 228 / 183 | 5.27 / 3.79 (-28%) / 3.78 (-28%) | 1.93 / 1.62 (-16%) / 1.61 (-17%) | 0 |
| `_MS_VS_TransformD_c5fd36bb_Wrapped~155` | f+t+w+h | 332 / 228 / 183 | 5.18 / 3.81 (-26%) / 3.75 (-28%) | 2.02 / 1.71 (-16%) / 1.64 (-19%) | 0 |
| `_MS_VS_TransformD_c5fd36bb_Wrapped~23` | f+t+w+h | 41 / 31 / 28 | 1.12 / 1.22 (+9%) / 0.71 (-36%) | 1.40 / 1.08 (-23%) / 0.94 (-33%) | 0 |

B1 against the sstruct row: zero -42..+2% a group (median -2%), fol_a -19..0% (median -5%).

**World (M, same binary `build/wrounds-x86_64/gta6rt`, pass timer `78,2,4` + split, per-pipeline geometry; wr-a defaults
15 windows, wr-b the 19 sstruct rows 14 windows, wr-d my 19 rows 14 windows; wr-c (my rows, 3 windows, wired stop at
world+15 s) not used).** Class cost at wr-a's group counts (each run's us a group x wr-a's groups a frame):

| class (rows; drawn in both runs) | defaults wr-a: ms a frame (us a group) | sstruct rows wr-b | wave-rounds rows wr-d | wr-d against wr-b |
|---|---:|---:|---:|---:|
| foliage (3; 2) | 15.8 (15.09) | 11.0 (-31%) | 11.3 (-29%) | +2% |
| shadows (4; 4) | 3.0 (8.02) | 2.6 (-14%) | 2.5 (-18%) | -4% |
| skin (6; 2) | 2.6 (25.46) | 2.3 (-14%) | 2.2 (-18%) | -5% |
| transformd (6; 5) | 5.9 (5.12) | 4.2 (-29%) | 4.4 (-26%) | +8% (one small row: 1.97 -> 3.60 us at 352 -> 151 groups) |
| **the 19 rows** | **27.3** | **20.1 (-26%)** | **20.4 (-25%)** | +1% |
| controls (6 shaders without a row) | 15.3 (3.84) | 15.2 (-1%) | 15.3 (-0%) | |

Per shader (us a group, wr-a / wr-b / wr-d): foliage~8 14.37 / 9.78 / 10.06; skin~8 16.99 / 12.30 / 12.50; c5fd36bb~153
21.00 / 14.25 / 13.88; 9e3a1555~50 25.42 / 22.25 / 21.04; a14f0f80~30 6.01 / 5.05 / 5.01; c5fd36bb~23 1.59 / 1.46 / 1.26.
- **The round-14 rows are verified in the world:** -26% of their geometry a frame (27.3 -> 20.1 ms at the same group
  counts), controls within 1%, boots normal. **My increment over them is not measurable in the world** (-5..+8% by
  class, inside the window-to-window spread; offline it is -1..-20%).
- GPU per presented frame (pass timer on, 10 s lines in the world): wr-a 334-439 ms, wr-b 356-378, wr-d 360-398; frames
  2.0-2.4 a second in all three. The 7 ms saved is ~2% of the frame: not separable there.
- Presented frames: none compared this session (wr-a/wr-b dumps were deleted by the first session; wr-d's world dumps
  need the scene probe, which my launcher did not enable). The rows are bit-identical on the probe inputs, so no
  output change is expected; the in-world presented-frame A/B is still owed before any row is proposed as default.
- wr-d ended on the footprint cap (14,931 MiB) at world+~60 s, wr-b on the wired stop (9,752) at world+~55 s, wr-c on the
  wired stop (9,836) at world+15 s; wr-a on the footprint cap.

### 6. Why the round-14 sst-a / sst-b runs stalled at boot (M, logs; same machine-load band)

| run | rows | load at start | archive open | game state 0x2 | first `XUser AddAsync` | world |
|---|---|---|---:|---:|---|---:|
| sst-a (13:07) | none (defaults) | 8.4, heavy job, cap 13,312 | 12.2 s | +15.6 s | after present 2,441 (~+103 s); the save provider never started | not reached (watchdog) |
| sst-b (13:14) | 3 sstruct rows | 6.9, no heavy job | **211.4 s** | +214.6 s | | after the watchdog |
| wr-a (15:09) | none (defaults) | 7.2 | 11.6 s | +14.2 s | after present 41 (~+23 s) | +95.7 s |
| wr-b (15:18) | the 19 sstruct rows | 6.3 | 12.0 s | +15.2 s | after present ~41 | +97.3 s |
| wr-c (15:46) | the 19 wave-rounds rows | 6.0 | 11.9 s | +14.7 s | after present ~41 | +84.6 s |

- **Not the rows:** sst-a had none, and the 19 rows (wr-b) and my 19 (wr-c, wr-d) boot like defaults at the same load.
- **sst-b = the archive open** (one call before any shader is used, 132 shards / 3.6 GB, 211 s against 11.6-12.2 s in the
  other four runs; cause inside Metal's archive load not found: no lock in our code; I: storage/compiler-service
  contention at that moment, not reproduced).
- **sst-a = a title-side wait:** presents ran at 30 fps throughout, but the title signed its user in ~80 s late and
  never initialised saves or opened the launch movie (no `BinkOpenWithOptions`), with load 8.4 and a heavy job; not
  reproduced in three later runs. Cause not found (I: a title timing dependency under CPU load).

### 7. Deliverables, commands, not done

- Rows (not default): `build/wrounds-x86_64/mesh/overlay.tsv` (19) and the four class overlays; with
  `GTA6RT_METAL_SHADER_OVERLAY=$PORT/build/wrounds-x86_64/mesh/overlay.tsv:<default list>` and
  `GTA6RT_METAL_ARCHIVE_TIERS=$PORT/build/pc7/arch-world:$PORT/build/wrounds-x86_64/arch`. For a default the lead should
  take the round-14 rows first (verified in the world above) and mine only after a presented-frame A/B.
- Rebuild a row: `python3 -I shaderc_msl/tools/wrounds.py overlay OUT --names-file F
  --flags=--fold-waterfalls,--barrier-tail,--wave-rounds,--half-shuffle`; batch A/B (one slot session):
  `wrounds_batch.py prep WORK LIST.tsv` then `wrounds_batch.py run WORK` (LIST: name TAB variants;variants).
- Census: `translator-fork/tools/wround_census.py DISASM OUT.jsonl SPV_DIR <flags>`, then
  `shaderc_msl/tools/wrounds_census_sum.py <passes.tsv|cost.tsv> OUT.jsonl...` (results `build/wrounds-x86_64/census/`).
- Probes: `wrounds_meet.mm` (rendezvous), `wrounds_lanemap.mm` (lane map + shuffles); binaries in
  `build/wrounds-x86_64/probe/`. World launcher `build/wrounds-x86_64/world_run.sh NAME OVERLAY|- TIER|-`.
- **Not done / next (ranked):** (1) compute: verify `--spill-lanes` on 00977 / 00974 (needs a capture whose textures
  are the title's, so the kernels write; then rows; the static count says -70% / -58% of their exchanges, 20 ms a frame
  of kernels). (2) Mesh branch votes: bound "saved mask restored inside the region" by the head's EXEC (the
  fall-through rule's main refusal, 10-19 votes in each top shader). (3) The heap-tindex hit path offline (an input
  with T# words at the traced addresses), then the layer's table. (4) A presented-frame A/B of the rows (scene probe on).
  (5) Reductions to one simd reduction + one combine: little to gain in the world set (section 1).

## Round 14, shader-structure worker (2026-11-27 11:15-14:00): translator fork; waterfall loops folded, structured prefix before the mesh epilogue; mesh probe -10..-36% a group on the long path, bit-identical

Translator copy `port/shaders_vk/translator-fork/` (leonida d3b8251b + the s2-make-game computed-I/J patch; `ORIGIN.md`;
writes the corpus byte for byte without the new flags), tool `tools/sstruct.py` (+ `sstruct_passes.py`,
`sstruct_cs_ab.mm`), tree `port/build/sstruct-x86_64`. M = measured, I = inferred. Offline only for every result below:
GPU jobs through `tools/tmem_slot.sh` (probe binaries `gta6rt_sstruct_*`), load 3-8 (other workers' world runs and
builds all along). Two world runs (sst-a/-b) did not reach the world (section 5). No shared source edited.

### 1. What the fork changes (flags; each only under `--wave64-emulate`)

- `--fold-waterfalls` (`tools/waterfall_fold.py`): a waterfall loop over a per-lane descriptor (readfirstlane of the
  descriptor words, equality compares ANDed into EXEC, the body, `s_xor exec` / `s_andn2_wrexec`, `s_cbranch_execnz`) runs
  once with each lane's own descriptor words: no readfirstlane exchange, no EXEC vote. Exact because each lane that is on
  at the head is on in exactly one iteration, the one whose first lane holds its own compared words; the rewrite is
  applied only when the body is lane-local (loads, explicit-LOD image reads, lane-local VALU, scalar loads; no store,
  atomic, LDS, export, barrier or cross-lane op), every readfirstlane word is compared with its own VGPR, nothing the
  loop computes per lane (descriptor copies, masks, SCC) is live after it, EXEC is restored by `s_mov_b64` right after,
  and a scalar load addressed through the per-lane copy loads only in lanes that are on (the others hold stale words).
  World mesh shaders: 17 of 368 have waterfalls (185 loops, 178 folded); foliage~8: 75 -> 9 readfirstlane rounds,
  16 -> 0 waterfall votes, 382 -> 262 switch cases.
- `--barrier-tail` (`wave64_emulate_opt.plan_structured_emulation`): leonida's structured plan for multi-wave groups
  refused every mesh shader because the epilogue's `s_barrier` sits in a wave-divergent region; now that region and what
  follows run in a tail scheduler and the code before it is emitted structured (inline spine blocks, sync-free regions,
  local mini-schedulers): foliage~8 one 382-case switch -> 5 switches, 225 cases. The mesh-speed `chain_segments` pass
  only chains the first switch, so the fork's rows use `chain_segments_all` (`tools/sstruct_passes.py`, same rule on
  every switch on the PC; without it the 9e3a1555 skin shaders lost 30-40%).
- `--readlane-batch`: `v_readlane_b32` of a VGPR the current exchange round already published reads that copy
  (lib_cs_00977 rounds 380 -> 186, 00974 326 -> 180, 01970 82 -> 20, 01969 53 -> 22). Not shipped (section 3).
- `--uniform-votes` (`tools/wave_uniform.py`): votes over lane masks whose bit is the same in all 64 lanes and
  readfirstlane/readlane of VGPRs that are the same in all 64 lanes take the lane's own value (whole-wave groups only).
  foliage~8: 71 -> 63 rounds, probe within noise (4.08 -> 4.02 us with the tail). Not shipped.

### 2. Mesh shaders: offline A/B (probe `mspeed_probe.mm`, safe+capture variants of every library, 2,048 groups, best of 5)

A = the shipped mspeed row (corpus translation + store recipe + private outputs + the mesh-speed passes); B = the same
build from the fork's translation (`chain_segments_all` for `chain_segments`). Each job times a warm-up copy of A, A,
the variants, then A again ("A" below = mean of A and late A): the first library a probe times runs ~13% slow, which
inflated my first numbers. Inputs: `zero` = zero heap (the longest path, 1 vertex a group), `fol_a` = the mesh-speed
worker's structured heap (~64 vertices a group). Every output word (positions, attributes, indices, cull flags, sizes)
compared: **0 differ in every row below**.

| frame # | mesh shader | title after mspeed: ms a frame / us a group | waterfalls folded | cases A -> fold -> fold+tail | zero: A / fold / fold+tail (us a group) | fol_a: A / fold / fold+tail | row |
|---:|---|---|---:|---|---|---|---|
| 1 | `+MS_VS_PropFoliageDeferred_7cf79608_Wrapped~8` | 18.2 / 15.13 | 18 | 382 -> 262 -> 235 | 5.97 / 4.48 (-25%) / 3.89 (-35%) | 2.04 / 2.04 (+0%) / 1.50 (-26%) | fold+tail |
| 3 | `1MSNC_VS_PropFoliageSkinDeferred_4352f5e1_Wrapped~8` | 7.9 / 17.06 | 18 | 375 -> 255 -> 228 | 6.23 / 4.75 (-24%) / 4.12 (-34%) | 2.30 / 2.34 (+2%) / 1.83 (-21%) | fold+tail |
| 4 | `(MSNC_VS_TransformSkinD_9e3a1555_Wrapped~50` | 4.4 / 28.21 | 12 | 331 -> 253 -> 228 | 3.65 / 3.36 (-8%) / 4.47 (+22%) | 2.07 / 2.07 (+0%) / 2.82 (+36%) | fold |
| 5 | `_MS_VS_TransformD_c5fd36bb_Wrapped~153` | 5.7 / 20.45 | 12 | 332 -> 254 -> 228 | 5.27 / 4.47 (-15%) / 3.84 (-27%) | 2.02 / 2.07 (+2%) / 1.64 (-19%) | fold+tail |
| 7 | `;MSNC_VS_CascadeShadows_drawskinnedTexture_a14f0f80_Wrapped~30` | 2.6 / 6.20 | 9 | 214 -> 154 -> 130 | 4.46 / 3.45 (-23%) / 3.78 (-15%) | 1.29 / 1.29 (+0%) / 1.48 (+14%) | fold |
| 9 | `_MS_VS_TransformD_c5fd36bb_Wrapped~23` | 2.0 / 1.80 | 0 | 41 -> 41 -> 31 | 1.22 / 1.26 (+4%) / 1.09 (-10%) | 1.35 / 1.39 (+3%) / 1.08 (-20%) | fold+tail |
| 10 | `_MS_VS_TransformD_c5fd36bb_Wrapped` | 1.3 / 4.20 | 0 | 62 -> 62 -> 41 | 1.00 / 1.01 (+0%) / 0.69 (-31%) | 1.14 / 1.14 (+0%) / 0.83 (-27%) | fold+tail |
|  | `'MSR_VS_TransformSkinD_1778b45a_Wrapped~1` | - | 2 | 103 -> 95 -> 85 | 1.62 / 1.64 (+1%) / 1.32 (-19%) | 1.77 / 1.80 (+1%) / 1.48 (-17%) | fold+tail |
|  | `(MSNC_VS_TransformSkinD_9e3a1555_Wrapped~46` | - | 6 | 193 -> 154 -> 131 | 2.95 / 2.63 (-11%) / 3.10 (+5%) | 1.57 / 1.55 (-1%) / 1.67 (+6%) | fold |
|  | `(MSNC_VS_TransformSkinD_9e3a1555_Wrapped~52` | - | 12 | 331 -> 253 -> 228 | 3.66 / 3.27 (-11%) / 4.50 (+23%) | 2.12 / 2.12 (+0%) / 2.92 (+38%) | fold |
|  | `)MSNC_VS_LinearDepthSkin_1b4b70ba_Wrapped~2` | - | 9 | 224 -> 164 -> 140 | 4.74 / 3.62 (-24%) / 3.06 (-35%) | 1.42 / 1.39 (-2%) / 1.03 (-28%) | fold+tail |
|  | `)MSNC_VS_LinearDepthSkin_f1f2249c_Wrapped~48` | - | 6 | 201 -> 162 -> 138 | 3.94 / 3.42 (-13%) / 2.84 (-28%) | 1.35 / 1.37 (+1%) / 1.00 (-26%) | fold+tail |
|  | `1MSNC_VS_PropFoliageSkinDeferred_4352f5e1_Wrapped~3` | - | 18 | 375 -> 255 -> 228 | 6.77 / 5.05 (-25%) / 4.32 (-36%) | 2.58 / 2.51 (-3%) / 1.93 (-25%) | fold+tail |
|  | `2MS_VS_CascadeShadows_drawTexture_04fe460e_Wrapped~31` | - | 9 | 221 -> 161 -> 137 | 4.28 / 3.25 (-24%) / 3.29 (-23%) | 1.13 / 1.12 (-1%) / 1.11 (-2%) | fold |
|  | `2MS_VS_CascadeShadows_drawTexture_65459485_Wrapped~48` | - | 6 | 199 -> 160 -> 136 | 3.62 / 3.06 (-15%) / 3.07 (-15%) | 1.10 / 1.09 (-1%) / 1.10 (+0%) | fold |
|  | `;MSNC_VS_CascadeShadows_drawskinnedTexture_a14f0f80_Wrapped~41` | - | 6 | 192 -> 153 -> 129 | 3.68 / 3.16 (-14%) / 3.41 (-7%) | 1.21 / 1.23 (+1%) / 1.38 (+14%) | fold |
|  | `_MS_VS_TransformD_c5fd36bb_Wrapped~149` | - | 6 | 195 -> 156 -> 133 | 2.93 / 2.65 (-10%) / 2.20 (-25%) | 1.52 / 1.51 (+0%) / 1.21 (-20%) | fold+tail |
|  | `_MS_VS_TransformD_c5fd36bb_Wrapped~151` | - | 17 | 386 -> 273 -> 247 | 6.13 / 4.78 (-22%) / 4.25 (-31%) | 2.16 / 2.15 (+0%) / 1.79 (-17%) | fold+tail |
|  | `_MS_VS_TransformD_c5fd36bb_Wrapped~155` | - | 12 | 332 -> 254 -> 228 | 5.25 / 4.43 (-16%) / 3.80 (-28%) | 1.97 / 2.11 (+7%) / 1.67 (-15%) | fold+tail |

- Choice rule (`build/sstruct-x86_64/select.py`): per shader the variant with the lowest mean ratio to A over both inputs,
  0 words differing, not slower than A by >3% on either input; ties to A within ~5% are noise (identical code timed twice
  differed by up to 8% in `c5fd36bb~23`'s run). `--barrier-tail` loses 15-38% on the 9e3a1555 skin family and on the
  a14f0f80 cascade shadows (cause not measured; I: inline exchange barriers in the structured prefix that every wave
  pays), so those keep `fold` only.
- Inferred in-title effect (not measured, section 5): the long-path ratios applied to the mspeed-after title costs give
  foliage~8 ~18.2 -> ~12-13.5 ms a frame, skin~8 ~7.9 -> ~5.2-6.2, c5fd36bb~153 ~5.7 -> ~4.2-4.6.
- Not A/B-able here (no row): `_MSR_VS_TransformSkinD_DetailMapsOff_NoDeform_34f92402` (split64: the capture variant
  does not fit the split MSL), `2MS_VS_TransformTerrainNormalTint_e74ae427~11/~8` (capture variant does not compile:
  no local `gl_Position`).
- Exactness limits: the probe inputs reach the folded loops with one descriptor value per wave (foliage's S# words are
  SGPRs moved into VGPRs); a run with the per-lane offset of the T# waterfall made lane-varying (`sstruct.py pert`,
  `v63 = v0 << 5`) was also bit-identical, but its trace saw no bindless lookups, so the divergent case rests on the
  construction above.

### 3. Compute kernels

- The top 10 by frame cost: 7 are wave32 kernels already structured with native subgroup ops (01905, 01921, 01267,
  00906, 01903, 01315, 01919) and 03004 is a single-wave `inline_all` program: the fork with all flags writes them byte
  for byte (checked), so before = after.
- 00977 / 00974 (cascade shadows, 16.3 + 4.2 ms a frame): `--fold-waterfalls --readlane-batch` built and A/B'd on the
  compute-speed worker's title captures (`build/cspeed-x86_64/cap2`, `cspeed_ab.mm`, `--shared-writes`) and on random
  inputs (`sstruct_cs_ab.mm`, every raw heap access bounded to the heap): 0 words differ, **but A writes nothing on any of
  these inputs** (changed_by_A 0), so the changed paths are not exercised; time on those paths 3.149 -> 3.250 ms /
  3.556 -> 3.713 ms for 10 dispatches (captures 0), equal on captures 1. Not verified, no gain shown: **no compute rows**.
  Built anyway: `build/sstruct-x86_64/cs-rl/overlay.tsv` (4 rows, do not load).
- No capture exists for 01970 / 01969.

### 4. Pixel shaders

The top 10 pixel shaders translate byte for byte with the fork's flags (no emulated rounds in a fragment program;
derivatives are already `dfdx`/`dfdy` and quad ops). Their PS waterfalls (62941270~7: 28 loops) run as subgroup ballot
loops whose descriptor lookup is broadcast from the first lane, so folding them needs the image-op codegen to keep a
per-lane index: not done.

### 5. Deliverables, commands, what is not done

- **Overlay (not default): `build/sstruct-x86_64/mesh/overlay.tsv`** (19 mesh rows, the variant chosen per shader
  as above; libraries in `ms-fold/cas`, `ms-ft/cas`). Use it in front of the default list:
  `GTA6RT_METAL_SHADER_OVERLAY=$PORT/build/sstruct-x86_64/mesh/overlay.tsv:<the default list>` and
  `GTA6RT_METAL_ARCHIVE_TIERS=$PORT/build/pc7/arch-world:$PORT/build/sstruct-x86_64/arch`.
- **Prebuild** (done, 135 pipelines that use the 19 rows, 0 refused; `build/sstruct-x86_64/arch`, 6 shards, 129 MiB incl. ~40 MiB of pipelines of rows I replaced):
  `python3 -I d3d12_metal/cache/tools/catalog_merge.py --base build/mspeed-x86_64/catalog-final.tsv --overlay build/sstruct-x86_64/mesh/overlay.tsv --out build/sstruct-x86_64/catalog-mesh.tsv`;
  `python3 -I shaderc_msl/tools/sstruct.py manifest build/sstruct-x86_64/prebuild-mesh.manifest.txt build/sstruct-x86_64/mesh/overlay.tsv build/mspeed-x86_64/final.manifest.txt build/pc7/arch-world/pcache-tier.txt`;
  `build/pc7-cache-x86_64/prepare_shaders --manifest build/sstruct-x86_64/prebuild-mesh.manifest.txt --catalog build/sstruct-x86_64/catalog-mesh.tsv --archive-dir build/sstruct-x86_64/arch --jobs 2 --title-jobs 1`.
  To fold into the tier: the same prepare_shaders line with `--archive-dir build/pc7/arch-world`.
- Rebuild rows: `sstruct.py overlay OUT --names-file F --flags=--fold-waterfalls[,--barrier-tail]`; A/B:
  `sstruct.py ab WORK NAME --inputs zero,fol_a "--flags=--fold-waterfalls;--fold-waterfalls,--barrier-tail"`.
- **World runs (sst-a defaults, sst-b with 3 rows; same binary, 200 s watchdog):** neither reached the world (a stalled
  boot: game state 0x2 at +15.6 s in a and +214.6 s in b, then story load after the watchdog), so no in-title number.
  0 failed command buffers, gpuEvent-gta6rt 9 before / 9 after each; present dumps deleted. The in-title per-group
  numbers are the next step (`build/sstruct-x86_64/ab_world.sh`).
- **Not done:** (1) structured control flow inside wave-divergent multi-wave regions: an exchange is a workgroup barrier
  and the two waves of a group may be on different paths there, so those regions stay PC-switch round loops (the
  remaining ~60 rounds of foliage are branch votes in them); removing them needs one SIMD group per wave (two lanes a
  thread) or exchange-free regions. (2) Descriptor lookup hoisting on the IR: not done (the MSL `hash_memo` memo stays).
  (3) PS waterfall folding (section 4). (4) Compute rows (section 3). (5) Divergent-descriptor exactness shown only by
  construction.

## Round 12, mesh-speed worker (2026-11-27 09:06-11:20): exact MSL passes on the translated mesh and pixel shaders; world G-buffer geometry -30%, fragment -58% a frame (same binary, pass timer)

Tree `port/build/mspeed-x86_64`. M = measured (probe, tool or title log), I = inferred. Offline GPU jobs through
`tools/tmem_slot.sh` (binary `gta6rt_mspeed_probe`); 8 world runs `mspeed-a..l` (one at a time, slot + probe lock,
hidden window, imported save, `GTA6RT_METAL_CB_ABORT_MS=2000`, cap 14,848 / 13,312 by the 05:00 rule, 4 Hz wired watch
at 9,728 MiB, fault_stop): **0 failed command buffers, 0 GPU page faults, gpuEvent-gta6rt 9 before and 9 after every
run**. Every world run ended on the wired watch or the footprint cap 10-65 s into the world (as for everyone this
round). Load 2-7 at run starts; other workers' runs and builds shared the machine.

### 1. What the generated code spends (M, offline; foliage `+MS_VS_PropFoliageDeferred_7cf79608_Wrapped~8` as the
title runs it: store recipe + private outputs; probe `tools/mspeed_probe.mm`, 2,048 groups, idle GPU, best of 5)

- The translation is an emulated-wave64 scheduler: every invocation runs one *segment* (a `case` of a switch over the
  PC) per *round*, every round ends in a workgroup barrier (device+threadgroup+texture flags) plus two per-invocation
  LDS atomics; segments that touch no LDS still ended their round. A wave64 is two SIMD groups, so every cross-lane op
  (readfirstlane, exec/vcc votes: 159 of 382 cases in foliage) is an LDS exchange over one round.
- Registers are NOT in memory: the AIR of foliage has 0 allocas (SROA), ~260 phis at each dispatch-loop header (every
  emulated register with an upward-exposed use somewhere is live across the dispatch). Driver scratch 157 MiB (about
  1.3 KiB a thread spilled), the same with every pass below.
- Per-output staging: gone with private outputs (default since 09:10 for 6 rows; my rows add it to 395 more).
- Typed-read three-way diamonds: present (66 samples x 3 in foliage); `merge_typed_reads` does not apply to mesh MSL
  as written (helper not emitted); not pursued.
- Synthetic inputs, not captured: the debug buffer is 64 KiB and its printed channels hold ~5.6k lossless words per
  10 s report, a group reads more, and I may not edit the adapter. Inputs are structure-aware heaps
  (`tools/mspeed_inputs.py`: descriptor tables of V#s, data patterns, a bindless table built from traced keys); a trace
  variant (`mspeed.py trace`) checks every load is inside the heap. The zero-heap path is the longest found (116
  segments a SIMD group, 154 rounds, 84 hash lookups); its 8.0 us a group is the title's order (13-20 us).

| foliage~8 variant (zero-heap path) | us a group | vs base |
|---|---:|---:|
| base (title code) | 8.03 | |
| chain_segments | 7.36 | -8% |
| round_counts_simd + barrier_tg_only | 7.03 | -12% |
| simd_votes | 8.09 | +1% |
| fp_inline | 7.44 | -7% |
| all five | 6.18 | -23% |
| all five + hash_memo | 5.78 | -28% |
| rfl_batch alone / with all | 8.89 / 6.57 | +11% / slower: **dropped** (3 KiB more workgroup memory) |
| ablations from "all five" (wrong outputs, attribution only): no bindless hash lookups / no exec selects / no 48-bit sign extension / no denormal flushes / all four | 5.01 / 5.92 / 5.96 / 6.12 / 4.55 | |

Rounds a group 154 -> 111 with chaining. Pixel shaders (no scheduler) carry 117-179 `[[clang::optnone]]` FP helper
calls each: `fp_inline` + `hash_memo` there, fragment probe (`mspeed_psjob.py`, 256x256): foliage PS 3.18 -> 1.31 ns a
pixel, `%PS_DeferredTextured_4dbafe93~6` 0.92 -> 0.68, `!PS_CompositeNMB_97148495` 0.91 -> 0.76 (structured input).

### 2. The passes (`tools/mspeed_passes.py`, MSL level, each exact by construction; `tools/mspeed_overlay.py` builds rows)

- `chain_segments`: a segment that touches no workgroup variable, no atomic/barrier/simd op and does not end the wave
  or wait at s_barrier sets the chain flag, so the next segment runs in the same round. Only when the program writes no
  device memory and no texture. Every memory-touching segment still ends its round, so two of them are still separated
  by a barrier; exchanges still start in one round and resume in the next for both halves of a wave (the decision is
  per segment). A thread chains at most 65,536 segments (the translator's guard).
- `round_counts_simd`: the two per-invocation round-count atomics -> `simd_sum` + one atomic per SIMD group (same sums).
- `barrier_tg_only`: the scheduler barrier orders threadgroup memory only when the program writes no device memory/texture.
- `simd_votes`: exchange votes -> one `atomic_or` per SIMD group of the `simd_or` (per-invocation fallback when the word
  differs inside a SIMD group); the sink-word stores of the non-clearing lanes (never read) dropped.
- `fp_inline`: SPIRV-Cross's NoContraction helpers (`spvFMul/FAdd/FSub/...`, `[[clang::optnone]]`, one call per float
  op) inlined with `#pragma clang fp contract(off) reassociate(off)`: still the same fma, nothing can fuse or reorder it.
- `hash_memo`: the bindless FNV lookup keeps its last T# and S# answer per invocation (pure in its key and the table;
  the adapter writes a table slot in place only when no submitted work can read it).
- `rfl_batch` (readfirstlane chains fused into one exchange): built, exact on the probe, slower; not in the overlay.

Exactness (M, `mspeed.py capture` + `tools/mspeed_cmp.py`, every output word bit-compared): foliage, 64 groups x 3
inputs (zero heap; structured: 3,991 vertices, 3,636 primitives, 67,847 non-zero vertex words; NaN/Inf/-0/denormal
heap: 3,530 / 3,462 / 60,010): **0 words differ** for every variant above. Pixel (3 shaders x 3 inputs incl.
NaN/Inf/-0/denormal float textures, ~6 M words, 489k non-finite): **0 differ**. Limits: synthetic inputs; 3 of the 636
pixel shaders and 1 of the 408 mesh shaders were compared on the GPU; the rest rely on the passes' construction.

### 3. In the title (M; same binary = `build/metal-play-x86_64/bin/gta6rt` of 09:17 copied to my tree; the same tiers
plus my archive; `GTA6RT_METAL_PASS_TIMING=78,2,4` + `_SPLIT=1`)

Before = defaults (`mspeed-e` + `mspeed-g`, 9 windows, 18 frames); after = `build/mspeed-x86_64/overlay.tsv` first
(`mspeed-h`, 10 windows, 20 frames). Single-pipeline segments, geometry = vertex-stage samples (per group is the
comparable number; groups per frame match within 10%):

| # | mesh shader | before: geometry ms/frame | groups/frame | us/group | after: geometry ms/frame | groups/frame | us/group | after/before (per group) | private outputs before |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `+MS_VS_PropFoliageDeferred_7cf79608_Wrapped~8` | 25.7 | 1281 | 20.03 | 18.2 | 1204 | 15.13 | 0.76 | yes |
| 2 | `_MSR_VS_TransformSkinD_DetailMapsOff_NoDeform_34f92402_Wrapped` | 24.4 | 1520 | 16.07 | 15.8 | 1428 | 11.09 | 0.69 | split64 |
| 3 | `1MSNC_VS_PropFoliageSkinDeferred_4352f5e1_Wrapped~8` | 10.9 | 481 | 22.61 | 7.9 | 462 | 17.06 | 0.75 | yes |
| 4 | `(MSNC_VS_TransformSkinD_9e3a1555_Wrapped~50` | 7.6 | 163 | 46.48 | 4.4 | 155 | 28.21 | 0.61 | no (added) |
| 5 | `_MS_VS_TransformD_c5fd36bb_Wrapped~153` | 7.3 | 287 | 25.45 | 5.7 | 278 | 20.45 | 0.80 | yes |
| 6 | `2MS_VS_TransformTerrainNormalTint_e74ae427_Wrapped~11` | 6.0 | 946 | 6.35 | 4.6 | 979 | 4.67 | 0.74 | yes |
| 7 | `;MSNC_VS_CascadeShadows_drawskinnedTexture_a14f0f80_Wrapped~30` | 3.5 | 388 | 8.95 | 2.6 | 424 | 6.20 | 0.69 | no (added) |
| 8 | `2MS_VS_TransformTerrainNormalTint_e74ae427_Wrapped~8` | 2.5 | 310 | 8.10 | 1.8 | 319 | 5.66 | 0.70 | yes |
| 9 | `_MS_VS_TransformD_c5fd36bb_Wrapped~23` | 2.2 | 931 | 2.40 | 2.0 | 1120 | 1.80 | 0.75 | yes |
| 10 | `_MS_VS_TransformD_c5fd36bb_Wrapped` | 2.2 | 263 | 8.30 | 1.3 | 317 | 4.20 | 0.51 | no (added) |

- Sum over all single-pipeline segments, per frame: **geometry 123.1 -> 86.5 ms (-30%), fragment 112.4 -> 47.3 ms
  (-58%)**; render encoders 410 -> 246 ms, compute 141 -> 133 (not touched). Foliage PS `490a951c~7` 29.4 -> 3.4 ms a
  frame, `33e09f97~7` 12.9 -> 2.7, `942fcba4~30` 4.1 -> 1.3, `a9c57b97~28` 3.7 -> 1.1, composite 5.5 -> 3.9.
- GPU per presented frame, 10 s lines in the world: with the timer 496-538 (before) vs 359-398 ms (after); without it
  (`mspeed-k` vs `-l`, one line each, both partly loading screen) 457.7 vs 360.5 ms (15 vs 20 presents in those
  10 s). Not 30 frames/s: the remaining cost is the scheduler itself (section 4).
- Look: same-binary on/off presents and scene dumps show the same scene, geometry and known artefacts (garbage band at
  rows ~380-410, black tile block, blue water blocks); depth coverage at upscaled frame 2 is 74.5% in both
  (`mspeed-k-scene` / `mspeed-l-scene`). The title is not deterministic run to run, so no pixel diff exists.
  Image: `port/run/present/mspeed-l-scene/scene_00006_gbuffer1.png` (G-buffer normals
  drawn by the overlay's mesh and pixel shaders; still wrong in the frame: albedo 17% non-zero, black tile block).

### 4. Deliverables

- Overlay: `build/mspeed-x86_64/overlay.tsv` (1,044 rows): 408 mesh rows = every mesh shader of the world tier
  (404, 927 pipelines) + 4 split64 rows the world uses (`_MSR_VS_TransformSkinD_DetailMapsOff_NoDeform_34f92402`,
  `0MS_VS_TransformD_DetailMapsOff_7095f810` x3; split kept, packed as msl-overrides does) with private outputs where
  they apply + chain_segments, round_counts_simd, barrier_tg_only, simd_votes, fp_inline, hash_memo; 636 pixel rows =
  every world pixel shader without integer-output variants (fp_inline, hash_memo). Libraries in `ov3/cas`,
  `ovps3/cas`; per-shader results `ov3/mspeed.jsonl`, `ovps3/mspeed.jsonl`.
- Pipelines: 1,875 pipelines (every tier pipeline that uses these shaders, plus this tree's recorded ones) built with `prepare_shaders` (catalog
  `build/mspeed-x86_64/catalog-final.tsv`, list `final.manifest.txt`) into `build/mspeed-x86_64/arch` (13 shards,
  653 MiB): **0 refused**. Until the cache worker folds them in, runs need
  `GTA6RT_METAL_ARCHIVE_TIERS=<port>/build/pc7/arch-world:<port>/build/mspeed-x86_64/arch`.
- Default list (device shim, the `GTA6RT_METAL_SHADER_OVERLAY` default string, `shims/d3d12_metal_device.cpp` ~10650):
  `(root + "/build/mspeed-x86_64/overlay.tsv:" + root + "/build/expo-x86_64/rectvs/manifest.tsv:" + root + "/build/gpass-x86_64/mop/overlay.tsv:" + root +`
- Tools: `mspeed.py` (msl, trace, safe, capture, count, lib), `mspeed_probe.mm` (mesh and fragment modes),
  `mspeed_inputs.py`, `mspeed_trace.py`, `mspeed_cmp.py`, `mspeed_psjob.py`, `mspeed_passes.py`, `mspeed_overlay.py`,
  `mspeed_passes_tsv.py` (per-shader tables from pass-timer TSVs). `tmem_slot.sh` now polls at 0.2 s.

### 5. Not done / next (ranked)

1. The structural cost: the PC-switch scheduler keeps ~260 emulated registers live at every dispatch and a round per
   exchange. The fix is in the translator (leonida, not mine): emit structured control flow per wave between exchange
   points (relooper over the known segment graph), and readfirstlane/vote exchanges for values it can prove uniform.
2. Compute: `fp_inline` + `hash_memo` apply unchanged to the library compute kernels (`lib_cs_02860..`, `02038..`,
   28-41 ms a frame): build rows the same way (`mspeed_overlay.py` is ms/ps only today) and A/B on captured data.
3. 283 world pixel shaders with integer-output variants (uintps rows) need the variants rebuilt with the passes.
4. Hash lookups still cost ~19% of the probe path (one FNV + probe per T#/S#): a per-draw resolved index would remove
   them (adapter + translator).

## Round 10, compiler-crash / mesh-fit worker (2026-11-27 04:58-05:45): the XPC crashes are a debug overlay; every world mesh pipeline builds

Tree `port/build/mcc-x86_64`. Offline only: no title run of mine (single-pipeline probes and prepare_shaders; load
1.3-10, another worker's title ran beside the tier rebuild). Measured unless marked inferred.

### 1. MTLCompilerService crashes (59 reports in ~/Library/Logs/DiagnosticReports at 05:00)

| group | reports | responsible process | crash | what was compiling |
|---|---|---|---|---|
| A | 37 (02:49-04:39) | gta6rt (d3m-s8-b..l, d3m-s9-a..f) | SIGSEGV/SIGBUS in libLLVM greedy register allocator (`RegAllocBase::allocatePhysRegs`), under `AGCModule<MeshProgramKey>::compileLLVMObject` | a mesh pipeline of the draw/mesh worker's debug overlay (`msl-debug2/3/4`, `msl_instrument.py --regs`) |
| B | 12 (11-26 00:36-02:32) | vkbench-arm64 | C++ exception in SROA `PromoteMemToReg` -> abort | MoltenVK benchmark, not the Metal path |
| C | 10 (11-26 05:20-14:55) | metal_test_mesh / none | `llvm::report_fatal_error` in a mesh program compile | round-3 mesh tests, not the title |

- Every pid in group A maps to a d3m run with a `msl-debug*` overlay (unified logs); no run without one logged an
  XPC error (gates-*, mem9-*, pc8-*, r9hc-*, uintps-*, r9as-*: 0). So "47-59 indirect mesh draws a frame refused,
  XPC_ERROR_CONNECTION_INTERRUPTED" is a debug-run artefact; production world pipelines never hit it (prepare_shaders
  built 2,394 + 2,972 world pipelines with 0 XPC errors).
- Reduced (offline, `d3d12_metal/tools/mesh_pso_probe.mm`): `msl-debug3` `_MS_VS_TransformD_c5fd36bb_Wrapped~17`
  crashes the service; the same 4,039-line MSL without its one register-dump line
  `for (k < 64) gta6rt_r[128 + k] = _1356[k];` (64 of the 256-entry emulated VGPR array copied out at one point in the
  giant PC switch) builds; k < 8 builds, k < 32 crashes, unroll-disabled loop crashes. 4 of 38 `msl-debug3` and 3 of 5
  `msl-debug6` mesh rows crash; the store's rows build. Not reduced further (the trigger is register pressure in a
  ~10k-value function, not one construct). Workaround for the debug tool (draw/mesh worker's file, request filed):
  dump at most 8 VGPRs a sample.
- Side effect to know: macOS keeps about 25 MTLCompilerService reports; my 10 offline crash probes made it evict 34
  older ones (one report of mine, `MTLCompilerService-2026-11-27-050219.ips`, responsible `mesh_pso_probe`, same
  signature). The full summary of all 59 is in my scratch notes only; the table above is it.

### 2. Mesh shaders over 32 KiB of threadgroup memory: outputs staged in thread variables (`tools/mesh_out_private.py`)

- Cause (MSL read): SPIRV-Cross stages every mesh output in a 128-entry threadgroup array (16 B per float4), e.g.
  `_MS_VS_TransformD_7095f810`: 16 float4 outputs x 128 = 32 KiB + uint3 indices 2 KiB + cull flags + the LDS
  emulation (275 uints) = 36,056 B; the ped shaders 15 outputs = 34,008 B. Packing vec3s (round 7) cannot fit them.
- In these translated shaders every staged output is written as `X[gl_LocalInvocationIndex]` and read back only in
  main0's copy as `X[spvVI]` / `X[spvPI]` (both `= gl_LocalInvocationIndex`), so no thread touches another thread's
  element. The pass turns each such array into one thread variable (`threadgroup spvUnsafeArray<float4,128>& X` ->
  `thread float4& X`, subscripts dropped, zero-initialised), after accounting for every use of the name (declaration,
  parameter, own-index subscript, bare argument, struct member; anything else: the shader is left alone). Threadgroup
  memory after: **1,112 B** (mesh sizes, `_6`, the LDS array) for 974 of 976 rows (2 keep 17,496 B of other shared arrays).
- Store-wide: 2,047 rows over the limits -> **976 hw-route rows privatised**, 1,071 not (all store `split64` rows: their
  split recipe writes vertices at computed indices). Overlay `build/mcc-x86_64/overlay.tsv` (976 rows, route `hw`,
  split columns cleared, pass list `+private_mesh_outputs`), 251 MB of libraries in `build/mcc-x86_64/cas`.
- Metal accepts them: the 38 world pipelines prep-world-f/-g refused, rebuilt with the overlay (`prep-test-a`):
  **37 mesh ok, 1 refused** (the vertex shader with DXGI format 17, not a mesh shader). All 608 distinct libraries of the
  976 rows through `mesh_pso_probe` (rasterisation off, one at a time, nice 15, 05:37-06:00): **608 ok, 0 failed, 0
  compiler-service crashes** (`build/mcc-x86_64/probe-all.tsv`).
- Not verified on the GPU: output equality against the original (the original cannot be built; no harness for these
  bindings). The argument is per-use accounting in the MSL; checked again on all 976 outputs (0 subscripts left on a
  privatised name). Risk (inferred): 16-18 float4 more live per thread at the copy; the values were already live in
  registers there, but a spill would be thread scratch (the memory worker's 04:50 note) — not measured.

### 3. World tier and refusals (build logs)

- Catalog `build/pc7/catalog-r9-mcc.tsv` = store + uint overlay + msl-overrides + this overlay (last wins, as the
  runtime's first-listed rule with this overlay first). `cache/tools/tier_refresh.sh 300`: 2,973 world pipelines
  (217 new from round-9/10 runs). prepare_shaders into `build/pc7/arch-world` (`prep-world-mcc-a`, 6.0 min, 343 s of it
  waiting for another worker's gta6rt, load 3.5-5.8): **2,972 ok, 1 refused** (DXGI format 17); 59 new builds, 98 shards,
  2.73 GB. All 762 world mesh pipelines build; 99 of them use a privatised shader.

| refusals (world list, build logs) | before (prep-world-f+g, 2,429 + 327 built) | after (prep-world-mcc-a, 2,973) |
|---|---|---|
| mesh: threadgroup 36,056 B | 20 | 0 |
| mesh: threadgroup 34,008 B | 17 | 0 |
| vertex input DXGI format 17 | 1 | 1 |
| XPC_ERROR_CONNECTION_INTERRUPTED | 0 (debug runs only, census 26-59 a frame) | 0 |

- Per frame in title censuses before (other workers' logs): hw mesh threadgroup 5.4-14.2 (d3m-s9-d/-k), 34,008-B class
  3.2, msl-overrides split64 rows 2.4-15.1 a frame (36,336 B / 29,888 + 31,968 B; those 6 rows are replaced by hw rows
  here). **After: not measured in the title** — the overlay is not in the adapter's default list yet (patch below), and
  no world run has used it.
- To use it now: `GTA6RT_METAL_SHADER_OVERLAY=$PORT/build/mcc-x86_64/overlay.tsv:$PORT/build/d3d12_metal-msl-overrides/manifest.tsv:$PORT/build/uintps-x86_64/overlay.tsv`.
  Default: `build/mcc-x86_64/patches/01-default-overlay-mesh-out-private.patch` (shims/d3d12_metal_device.cpp, the
  overlay default string only; dry-run applies to the 05:20 file).

Reproduce: `python3 -I port/shaderc_msl/tools/mesh_out_private.py port/build/mcc-x86_64 --list port/build/mcc-x86_64/scan-names.txt --jobs 2`
(names = rows `mesh_tg_pack.jsonl` marks still_over / split / error), then the catalog_merge and prepare_shaders lines above.

## Round 9 (2026-11-27, 05:00-): thread-private memory (driver scratch) and the loop cap

Tree `port/build/tmem-x86_64` (offline: no title run). **M** = measured here, **I** = inferred. Every GPU job ran
through `tools/tmem_slot.sh` (waits until no `gta6rt*` process exists and no other probe holds its lock; the probe
binaries are named `gta6rt_tmem_*`, so the world-run scripts that poll the slot wait for them).

### 1. What allocates the scratch, and how it was measured (M)

- `tools/tmem_probe.mm`: one fresh device, one pipeline (or a list of them on one device), then an **indirect**
  dispatch/draw whose argument buffer holds **0 groups / 0 vertices**: no thread runs, so nothing a title shader does
  can fault or spin, yet the driver allocates the per-thread private memory exactly as for a real dispatch
  (calibration on own kernels: indirect-zero +1,048.6 MiB = direct 1-group +1,044.6 MiB for 16 KiB a thread).
  Graphics ledger delta (`task_vm_info.ledger_tag_graphics_footprint`) = phys_footprint delta in every row.
- Calibration (own kernel, dynamically indexed array, compute): 0 / 1 / 4 / 8 / 16 / 24 / 32 KiB a thread ->
  80.6 / 140.6 / 320.6 / 564.6 / 1,048.6 / 1,532.6 / 2,016.6 MiB. So **delta = 80.6 MiB + 60.5 MiB per KiB a thread**
  (80.6 MiB is what any first dispatch adds).
- **Compute and render pools are separate and add up** (M): 00968 (compute) then a 16 KiB fragment shader on the same
  device: +1,524.8 then +1,083.2 MiB; in the other order +1,083.6 then +1,524.3. A vertex shader after the fragment
  added 0. Within compute, the largest kernel decides (staircase: once 00968 is in, later kernels add only 16 MiB
  code-heap steps).

### 2. Ranking of the world list (`build/pc7/lists/world-r8-300.specs`, catalog `build/pc7/catalog-r8.tsv`)

Static (`tools/tmem_rank.py`, all 2,861 shaders of the list, SPIR-V Function/Private aggregates, `rank.tsv/json`):
the largest declared thread aggregates are **3.0 KiB** (the emulated register files: `s[256]` + `v[128]` uint arrays
plus small Private arrays), of which at most **1.4 KiB** is indexed with a run-time value. No world shader declares a
large indexable temp; the constant tables are already `constant` in the MSL. So the 24 KiB below is **compiler spill**,
not a declared array (M for the SPIR-V, I for "spill": the AIR of 00968 has 0 allocas).

Measured, compute (all 1,098 world compute kernels on one device from `build/pc7/arch-world`, 1,098 archive hits,
then the step-makers each alone on a fresh device; `cs_pass1.txt`, `cs_pass2.txt`):

| kernel | fresh-device delta (MiB) | per thread (KiB) |
|---|---:|---:|
| **library/lib_cs_00968** (8x8, a 441-texel min/max gather) | **1,524.8** | **23.9** |
| library/lib_cs_00977 | 349.6 | 4.4 |
| library/lib_cs_00974 | 301.5 | 3.6 |
| library/lib_cs_02912 | 252.8 | 2.8 |
| library/lib_cs_03417 | 192.7 | 1.9 |
| library/lib_cs_00872 | 168.6 | 1.5 |
| 01940 / 03216 / 01189 / 03413 / 01720 | 132.6 / 124.6 / 108.7 / 108.6 / 100.6 | <= 0.9 |
| the families named by the gates worker: 01449, 01452, 01460-01462, 01467, 01468 | 88.6-92.7 | ~0.1 |

The whole list on one device without 00968 peaks at the 00977 step; with it, 00968 is the step (+1,272 MiB on top of
266). **00968 alone (1.44 GiB above the first-dispatch 80 MiB) matches the memory worker's +1.4-1.8 GiB in one second at
world+3-5 s** (I: same size, same ledger; the kernel's first dispatch time in the world is not known).

Measured, render (`tools/tmem_render.py` + probe `rlist`: pixel shaders with a generated vertex function writing every
user input, mesh shaders with their object stage for split64, vertex shaders; `render_pass1.txt`, `render_ps1.txt`,
`psrest/`): the render pool is led by pixel shaders: `%PS_DeferredTextured_4dbafe93_Wrapped~23` **580.2 MiB alone
(~8.3 KiB a thread)**, `~24` 520.2, `~19` 376.0, `(PS_ResolveWaterSurface_a0e5e558` 232.2, `%PS_TexturedDeferred_34f92402`
184.3; vertex/mesh peak at ~200 (`VS_RasterizeWaterIndirectHW_WithLODStitching_81fb48ad` 214.5,
`&MS_VS_TransformSkinD_34f92402` 198.5, per-row values on a shared device).
All 1,149 world pixel shaders created and probed (0 failures); the 259 largest (TL_PS_*, PS_MIRROR_*) peak at 306 MiB on
a shared device.

### 3. Cause in 00968 and the transform (M)

- The translator lowers a typeless image load to a three-way branch on the V# format bits with one typed read per arm
  (int / uint / float view of the same descriptor), each arm followed by the same register writes. 00968 has 441
  such diamonds (1,323 reads). Diagnostics on the MSL (not shipped): dropping the float arm's reads -> 17 KiB; reading
  through one view in all arms (LLVM merges the arms) -> 0.7 KiB; `-Os`, `make_uniform` on the conditions, a
  `simdgroup_barrier`/`threadgroup_barrier`/thread fence (mem_texture) before every diamond, SSA-promoting the register
  arrays (`spirv-opt --scalar-replacement --ssa-rewrite`): all unchanged at 1,524.8. So the Apple compiler speculates
  all three reads of every diamond and keeps their results: ~16 B a read (I: from the per-read slope).
- **`merge_typed_reads`** (`tools/tmem.py`, recipe pass `--merge-typed-reads`, MSL level): a diamond whose three arms
  are identical except for the typed op (`read`/`sample`/`gather`/`*_compare`, same descriptor index and arguments,
  same result type), and whose conditions use no variable the arms assign, becomes one copy of the arm body in which
  each op is a call of a `noinline` template helper `spvTypedOpN(c1, c2, viewA[i], viewB[i], viewC[i], args...)` that
  holds the branch: `if (c1) return wrapA(viewA.op(args)); if (c2) return wrapB(...); return wrapC(...)`.
  **Why equivalent:** the helper evaluates exactly the read the original's taken arm evaluates, with the same
  arguments and the same conversion (`uint4(int4)`, bit cast, ...), at the same point of the same statement; the
  conditions are pure (constant tables, uniform bools) and not assigned in the arm, so evaluating them per call gives
  the original's choice; the rest of the arm is the same text. The inline (`always_inline`) form gives 1,524.8 again:
  the call boundary is what stops the speculation.
- Per-thread memory, recipe-built metallibs (`try3/res.txt`, fresh device each):

| kernel | before (MiB / KiB a thread) | after | ops merged |
|---|---:|---:|---:|
| **00968** | **1,524.8 / 23.9** | **100.7 / 0.33** | 441 |
| 02912 | 252.8 / 2.8 | 124.8 / 0.73 | 58 |
| 00977 (built, not in the overlay) | 349.6 / 4.4 | 197.6 / 1.9 | 200 |
| 00974 (built, not in the overlay) | 301.5 / 3.6 | 181.5 / 1.7 | 150 |
| top pixel shaders (MSL probe only) | 580.2 / 520.2 / 376.0 / 232.2 / 184.3 | 560.2 / 492.2 / 352.0 / 188.2 / 184.3 | 34-79 |

  Pixel shaders gain little: their spill has another cause (not found; `%PS_DeferredTextured_4dbafe93~23` has no
  dynamically indexed array, 381 `simd_any`, 215 typed ops). Not in the overlay.
- **A/B on random inputs** (`tools/tmem_ab.mm` + `tools/tmem_abcfg.py`; the contract bindings: a bindless table with an
  entry for every 8-word heap window, typed textures per slot matching the arm that reads it, write views, push block,
  heap at the push address; inputs from the kernel's own format tables so all three arms are taken; old store metallib
  vs new, bit-for-bit over every writable texture, the heap and the table):
  - 00968: 5 seeds, 4x4 groups of 8x8: **0 of 221,195 words differ**; 5,184-6,144 words written by the kernel per seed.
    GPU time for 20 dispatches (best of 5, loaded GPU): A 2.79-4.57 ms, B 1.79-3.37 ms (no slowdown measured).
  - 02912: 5 seeds "small" + 3 "safe" layout: 0 differ; 4,096 words written. A 0.77-1.84 ms, B 0.48-0.75 ms.
  - 00977 / 00974: no input I could build safely made them write anything (0 words changed, validation layer on),
    so they are **not verified and not in the overlay**.
  - Safety: 00968's raw loads sit at the heap base + push word 5 + constants, so its "small" layout stays in the heap;
    kernels that chase buffer V#s ran first with `MTL_SHADER_VALIDATION=1` (no report), with the "safe" layout (every
    heap/push word with its low 16 bits clear, texture data masked to 16 bits, 32 MiB heap).

### 4. Loop cap (`--loop-cap N`, recipe pass `loop_cap`, off by default)

- Every `for (;;)` (how SPIRV-Cross prints each loop of the translation) gets a counter declared at the top of its
  function (so re-entries of an inner loop count too); a lane leaves the loop once that header has run N trips
  (overlay: N = 2^14). Translator loops are wave-uniform (exec-mask control), so the lanes of a wave leave together
  and barriers in the loop stay matched (I). The translator's own guard (65,536 per entry) stays.
- Applied (overlay): 01449 (2 loops), 01452 (1), 01461 (3), 01462 (1), 01464 (1), 01467 (2). **01460, 01463, 01465,
  01466, 01468 have no loop at all** (0 `for`/`while`/`do` in their MSL), so a GPU timeout there is not a loop spin
  (I: long straight-line work or a large dispatch); no row for them (a row would only cost an archive miss).
- Checks (M): capped vs store on random "safe" inputs, 1 group, validation on: 0 differ for all six (3 seeds each;
  weak: these inputs exercise 0-2 written words). The mechanism on an own kernel (`capt/`): a loop ending after 100
  trips gives 100 trips capped and uncapped; a loop whose exit is never reached ends at 16,384 trips, 1.76 ms.
  **Incident:** my uncapped control of that test spun one lane for 2.76e9 trips: a 62 s command buffer (status
  completed, no error, 0 new gpuEvent reports, still 9 gpuEvent-gta6rt in DiagnosticReports at 05:43); it held the GPU
  while it ran. Earlier, one synthetic calibration probe started while a gta6rt was running (my first slot check only
  counted processes); every later job went through `tmem_slot.sh`.

### 5. Overlay (delivered)

`build/tmem-x86_64/overlay.tsv` (8 rows, format of the uint overlay, libraries in `build/tmem-x86_64/cas`, report
`overlay.json`): merge_typed_reads: `library/lib_cs_00968`, `library/lib_cs_02912`; loop_cap 16384: `01449 01452
01461 01462 01464 01467`. Built by `tools/tmem_overlay.py` from each shader's current catalog row (rebuilding without
the new passes reproduced the catalog key for all 8: `--check-key`); binding plans equal to the store's rows.
Load (first listed wins): `GTA6RT_METAL_SHADER_OVERLAY=<port>/build/tmem-x86_64/overlay.tsv:<port>/build/d3d12_metal-msl-overrides/manifest.tsv:<port>/build/uintps-x86_64/overlay.tsv`.

Expected saving (I, from the per-kernel M values and the "largest kernel decides" staircase): the compute pool goes
from 1,524.8 MiB (00968) to the next kernel, 00977 at 349.6 MiB: **-1,175 MiB**; with 00977/00974 verified and added
it would be 197.6 MiB (-1,327 MiB). The render pool (~580 MiB, a pixel shader) is unchanged. Not confirmed in a world
run (left to the memory worker: request in run/requests/d3d12_metal.md, 06:06).

### Files

`tools/tmem.py` (passes), `tools/tmem_rank.py` (static ranking), `tools/tmem_render.py` (render probe rows),
`tools/tmem_probe.mm` (scratch probe: `synth`, `list`, `rlist`; `TMEM_KEEP=1` keeps pipelines alive),
`tools/tmem_ab.mm` + `tools/tmem_abcfg.py` (A/B), `tools/tmem_overlay.py` (overlay), `tools/tmem_slot.sh` (slot).
`tools/shaderc_msl.py`: options `merge_typed_reads`, `loop_cap` (CLI `--merge-typed-reads`, `--loop-cap N`), MSL
fix-ups, in the cache key. Outputs: `build/tmem-x86_64/{rank.tsv,cs_pass*.txt,alone/,render_*.txt,psrest/,ab/,try3/}`.

### Next

1. Real-data A/B for 00977/00974 (needs buffer V#s that point into the test heap), then add them (-150 MiB more).
2. The pixel spill (`PS_DeferredTextured_4dbafe93` ~8 KiB a thread, 580 MiB render pool): find the construct the way
   section 3 did (truncation is useless: the outputs are at the end, so DCE removes everything).
3. World confirmation (memory worker): the graphics ledger step at world+3-5 s should drop from +1.4-1.8 GiB to
   ~+0.3 GiB with the overlay.

## Round 8 (2026-11-27, 02:15-): pixel output-type variants, library compute shrink, FSR4 03/18

Tree `port/build/uintps-x86_64`. Offline unless a run is named. Load average 6-13 throughout (another worker's title
ran beside most of it); timings are loaded timings.

### 1. Float outputs to integer render targets (measured)

- **Cause.** The translation writes every colour export as a vec4 float. Metal refuses a float output to a uint/sint
  attachment ("output of type float4 is not compatible with a MTLPixelFormatR32Uint color attachment"): 170
  tiled-lighting rect-list draws a frame (RGBA16F + R32Uint), 27 RG32Uint, a few RGBA32Uint.
- **What the value is.** The DXBC OSG1 signatures declare these targets `uint`, yet the console ISA exports them
  through `v_cvt_pkrtz_f16_f32` + `exp ... compr` (`&PS_HairStrandVBuffer`: `exp mrt0 pkrtz(v2, v3) compr`;
  `(TL_PS_PBR_MATERIAL_EYE` target 1: `pkrtz(v6, v6)`), and the translator decodes that as two f16 halves. So the
  binaries are compiled for an FP16 export and the console binds the real export format with the PSO (inferred; the
  registers hold integers: the classifier traces them to integer ops, `pk:int`). Neither "bit-cast the float output"
  nor "pack the halves" gives the register value; the variant exports the **32-bit inputs of the pack**.
- **Variant** (`tools/out_types.py`, recipe pass `output_variants`): one extra entry `main0_o<code>` per code in the
  same metallib (code = one char per colour location: f/u/i, trailing f dropped; `fu` = RGBA16F + R32Uint). In it a
  compressed component takes the pack's input (same block: directly; across blocks, the translator's "any lane
  active" shape: Function-scope shadow registers written beside every store to the register), the float output
  becomes a Private shadow and every return writes the uint/int output by bit cast. A float-declared location keeps
  the bit-cast rule (D3D: undefined) - no list pipeline needs that (0 such pairs).
- **Selection** (port/metal `mtl_pipeline.mm` `fragment_of`, render and mesh pipelines): with an integer colour
  attachment it takes `<entry>_o<code>` from the pixel library when present; otherwise as before, plus a log line
  naming the missing entry. Archives see an ordinary pipeline, so they prebuild.
- **Default.** `shaderc_msl.py` adds the signature's code for every pixel shader (DXBC beside the corpus; sub-corpora
  resolved), also for the adapter's on-demand builds; `--output-variants a,b` adds more.
- **Corpus** (`tools/output_variants.py scan`, `<tree>/scan.json`, list `warmup/output_variants.tsv`): 964 of
  12,112 pixel shaders declare an integer SV_Target (codes u 658, fu 303, uu 1, ffu 1, i 1); all 964 need a
  variant; 0 lossy exports (every integer component traced to its pack input). In the world lists (pc7 specs + 5
  recorded manifests): 228 shaders, 1,795 pipelines with an integer target: tiled lighting `*TL_PS_*` (180),
  `*STUDIOSHOT*` (30), `PS_*VfxVBuffer*` (13), water raster (2), hair strand v-buffer, quad mask, `exe/container_02`.
  The other 736: VfxVBuffer_AlphaClip variants (629), more TL (60), `*PS_MIRROR*` (30), water, Bink encode, masks.
- **Tests.** `tests/outvar/` (ctest `shaderc_msl_outvar_render`, x86_64 and arm64, debug layer + shader validation):
  a translator-shaped shader (software pkrtz, register array, exec selects; plain and `--branch`) built with
  `u,ui,fu`, drawn into R32Uint, RG32Uint, RGBA32Uint + R32Sint, RGBA16F + R32Uint: **156 of 156 channel values
  exact** per run, patterns including float denormals (1, 5, 0x7fffff), NaN/sNaN/inf, 0xffffffff; the base entry is
  refused with R32Uint and a mismatched code is refused (controls). Real shaders through port/metal
  (`prepare_shaders` built in this tree): 33 of 33 list pipelines with integer targets created from the variant
  libraries; the same 11 from the store's libraries: 11 of 11 refused with the title's messages.
- **Built**: 964 + 12 rows (`tools/output_variants.py build`): `<tree>/overlay.tsv` (976 rows, store root),
  `<tree>/manifest.tsv` (store + rows), `<tree>/manifest-s4.tsv` (the S4 mesh override manifest + rows). Each
  variant costs a second fragment function in the library (~6 s of compile per TL shader, 2 jobs).

### 1b. In the title (two runs, my tree `build/uintps-x86_64/host`, live sources of 03:02, default settings)

`build/uintps-x86_64/run_world.sh` (s7_world_run.sh with this tree, private rundir), B from +100 s,
`GTA6RT_METAL_SHADER_MANIFEST=build/uintps-x86_64/manifest.tsv`, tiers `build/pc7/arch-world:build/uintps-x86_64/arch-int`.
Alone on the machine (slot polled), load 7-9.

| run | world at | end | in the world |
|---|---:|---|---:|
| uintps-a | +71.9 s | footprint cap (exit 4, 16.6 GiB; Metal buffers 2.0 GiB, "other" 2.85 GiB) | 28 s |
| uintps-b (+ `GTA6RT_METAL_SCENE_DUMP` frames 1..29 every 4) | +71.6 s | footprint cap (exit 4, 16.5 GiB) | 75 s |

- **Indirect rect-list (tiled lighting): 257.0 a frame, recorded 257.0** (round 7: 170 refused); 282.7 of 282.7 at
  t=142 s. No "not compatible with a MTLPixelFormat" line and no missing-variant line in either log. Draws to
  RG32Uint/RGBA32Uint: recorded (none refused).
- Workgroup-memory refusals: only the 4 x_buf shaders remain (`lib_cs_03098 03100 03148 03149`); dispatches 1,672
  a frame, recorded 1,672 (round 7: 1 refused a frame plus compiling).
- Also in these runs (not mine: the draw/mesh worker's narrowed guard in the live sources): indirect mesh 2,206-2,806
  a frame, 2,191-2,779 recorded (round 7: 0).
- **Scene colour is no longer zero**: 75-100% of texels non-zero in 7 of 8 dumps (frame 17: all zero). It shows the
  sky: atmosphere, volumetric clouds with stars, and in frame 21 a sunset horizon with blurred tree silhouettes over a
  flat blue lower half. Kept: `run/present/uintps-b-first-sky-colour.png` (frame 21). What is wrong in it: no mesh
  geometry at all - every G-buffer target is 0 except a constant 0.502 normal target, depth is the far plane
  everywhere except the top/bottom letterbox bars (6.7% of texels at 1.0), so the 2,780 recorded mesh draws a
  frame still rasterise nothing; the lower half is flat blue, the silhouettes are blurred (a sky/horizon impostor or
  reflection, inferred), letterbox bars are in the scene target. Which change made the sky appear is not separated
  (the tiled-lighting composite and the guard narrowing landed together, inferred).

### 2. Other refusal classes (round-7 logs d3m-s7-a..k, pc7-*, up7-a..f; per-frame counts from the work census)

| class | count | side | done |
|---|---|---|---|
| float output to R32Uint / RG32Uint / RGBA32Uint | 170 + 27 + 4 draws/frame | translator | section 1 |
| mesh threadgroup memory 36,056 / 35,544 / 34,008 B, split64 36,336 B, TG + mesh 31,960 + 30,720 | 55-113 / 13 / 9-22 / 6-15 / 3 draws/frame | translator (SPIRV-Cross staging) | draw/mesh worker's `mesh_tg_pack.py` overlay (120 rows, default overlay this round); not duplicated here |
| library compute over 32 KiB workgroup memory: 14 PSOs (15 dispatches/frame) | 14 | translator: `batch.shader_opts` never looked up a sub-corpus DXBC, so no `shrink_lds` for `library/` | **10 fixed** (`lib_cs_01202 02048 02049 03103 03108 03113 03114 03116 03121 03141`, rebuilt with `shrink_lds`, 10 of 10 compute pipelines created); 4 (`03098 03100 03148 03149`: 32 KiB real LDS + 8.6 KiB exchange) need `x_buf_device` + an adapter scratch binding (adapter) |
| conservative rasterization | 22 PSOs, ~1 draw/frame | Metal has none (adapter policy) | - |
| Xbox slot 55 CreateDerivedPipelineState "no reason recorded" | 8-422 PSOs | layer | - |
| Xbox slot 86 CreatePipelineState | 2 | layer | - |
| `GTA6RT_METAL_REFUSE_CS` | 2 | diagnostic switch | - |

No output-count mismatch, missing-depth, sample-mask or unsupported-format refusal is in these logs.

### 3. FSR4 programs 03 and 18 (measured)

Built from `spike/r6-fsr4/corpus/fspx` (byte-identical to `build/shaders_vk/apple/spirv/fspx`): both ok, compute
pipelines created through port/metal (03: 2.3 s, 18: 1.3 s); rows `fspx/amd_fidelityfx_upscaler_xbox_{03,18}` in
the overlay. Not dispatched.

### Use

**Default from trees built after 03:24**: the adapter loads `build/uintps-x86_64/overlay.tsv` after the mesh
overlay (draw/mesh worker's `GTA6RT_METAL_SHADER_OVERLAY` list); the overlay's libraries live in
`build/uintps-x86_64/cas` (keep both). Older trees: `GTA6RT_METAL_SHADER_MANIFEST=port/build/uintps-x86_64/manifest.tsv`
(with the S4 mesh rows: `manifest-s4.tsv`); the selection needs port/metal from 02:50 on. Prebuilt archive of the 240
pipelines (228 integer-target list specs + the 10 compute + 2 FSR4): `<tree>/arch-int`
(`GTA6RT_METAL_ARCHIVE_TIERS=build/pc7/arch-world:build/uintps-x86_64/arch-int`; offered to the cache worker's tier).
Rebuild after a corpus change: `tools/output_variants.py scan --lists ... --out <tree>` then
`build --out <tree> --also <names> --rows <fspx rows>` (resumable, `build.jsonl`).

### Not done / risks

- No console reference for the integer values: the "export the pack's inputs" rule rests on the OSG1 types and
  the ISA reading above (inferred); the render test proves the transform delivers those inputs exactly.
- The 4 x_buf compute shaders need an adapter scratch binding; conservative-raster and layer refusals are not
  translator-side.
- A pipeline pairing a float-declared output with an integer target gets no variant unless `--output-variants`
  names it (none in the lists).
- The store manifest itself (`build/shaderc_msl/runs/main`) is unchanged; a full store rebuild now produces these
  rows by default (signature-derived codes, sub-corpus DXBC lookup).

## Round 4 addition (2026-11-26, by port/d3d12_metal): `--dual-source`

The adapter measured 121 of the first 400 mesh PSOs refused by Metal with "Fragment shader does not write to render
target color(0), index(1) that is required for blending": dual-source-blend PSOs (SRC1 blend factors). The console
exports blend source 1 as MRT1, so the translation writes it at Location 1 (e.g. `+PS_Cable_MirrorReflection_5863fb9a`:
outputs at Locations 0 and 1). New SPIR-V pass `spv.dual_source` (flag `--dual-source`, pixel shaders only): the
Location 1 output moves to Location 0 Index 1, so SPIRV-Cross writes `[[color(0), index(1)]]` (checked on that shader:
`float4 m_4 [[color(0), index(1)]]`, metallib built). A no-op when the shader has no Location 0 and 1 outputs; the pass
is in the cache key, so variants never collide with the store's libraries. The adapter builds the variant on demand for
PSOs whose blend state names SRC1 factors.

## Round 3 summary (2026-11-26, 15:20-19:40)

Every shader of the corpus now has a defined path; counts are exact and recomputed from the files named in each line
(`tools/final_counts.py`, `port/build/shaderc_msl/final_counts.json`).

- **Batch (item 1):** resumed 15:20, finished 19:40 (real wall time 4 h 20 min (15658 s), at most 3 jobs; the batch driver
  keeps huge kernels (SPIR-V >= 6 MiB) one at a time and reads the job count from a file). Final rows per stage in
  section R3.1. 29,082 of 29,277 shaders built (main 26,308 of 26,503, library 2,683, exe 12, fspx 27, bvh 52), 0 failures other than the 195 geometry shaders.
- **64-vertex meshlet split (item 2): implemented as a SPIR-V transform** (`tools/mesh_split.py`, no translator
  patch): object stage + mesh stage, each original group launches `chunks` mesh groups that each emit at most `vmax`
  vertices. **1,135 of 1,135** shaders that need it (1,051 step-3 + 84 step-2 whose own pipeline fails) built and
  created a Metal mesh pipeline (object + mesh); outputs equal the unsplit shader run as compute on the GPU for 7
  real shaders x 16 groups (V=94, P=84: 1,344 triangles each; 4 of them also at V=P=128: 2,048 triangles each); the generated
  partition code, run on the CPU on 65,000 synthetic meshlets (about 6.9 M triangles), emits every triangle exactly once
  with 0 violations. Limits of that evidence: R3.2.
- **Remaining buckets (item 3):** route flag in the manifest for all 9,282 mesh shaders: `hw` 8,097, `split64`
  1,135, `mesh_as_compute` 50 (the 50 over 124 scalars: translator `--mesh-compute` kernel + generated vertex
  shader, both built, layout in the manifest). The 4 threadgroup-memory compute shaders: built with the exchange buffer
  moved to device memory (SPIR-V transform `tools/cs_xbuf.py`), 4/4 compute pipelines created. GS: 195 have no Metal
  stage (`unsupported.tsv`).
- **Review findings (item 4):** the never-built shaders counted as passing are built (R3.1); 1-job baseline measured
  (R3.1); the compute pipeline sweep (1,942 compute pipelines created, 0 refused, 0 timeouts, max 548 s) finds no hang;
  the reviewer's hung probe is attributed by elimination to one of the huge kernels (R3.5).
- **3 vertex shaders that hang the GPU (item 5):** cause found with a watchdog (R3.6): a data-dependent loop limit
  read from the constant table, bounded by the translator's 65,536-iteration guard; with the limit read as 64 or
  1,024 the draw takes 0.03-0.05 ms; hangs with limits >= 1,048,576. Not a lowering fault.
- **Warm-up (item 6):** 392 boot-path pipelines (3 graphics + 1 compute used in the logged boot window, 120 sibling
  UI/blit/Bink graphics, 268 warm-up compute) built into a `MTLBinaryArchive` (arm64 and x86_64 keys, 11.4 MB each);
  warm run 392 of 392 from the archive (0.14-0.15 s). Files and contract: R3.7.
- **GPU hangs I caused:** 16 (12 intended: the vertex-shader hang matrix of R3.6; 4 unintended: a synthetic mesh shader,
  R3.2). Each run started while no gta6rt process existed, under a watchdog; a hang fails other processes' command buffers
  on this GPU. The synthetic shader's cause is not found and is unrelated to the transform (the unsplit shader hangs identically).


## R3.1 Batch to completion (item 1) and the never-built shaders (item 4)

`tools/batch.py` now: at most 3 jobs (`--jobs`, default cap 3; `--jobs-file` re-read after every shader so the count can be
lowered while other Metal work runs), shaders with SPIR-V >= 6 MiB (`--huge-mb`) run one at a time in a free slot,
`--names-file` for exact lists. Resumed with `--fast-resume` at 15:20 over the same corpus (`spike/s2-make-game/work/shaders/spirv`
and its `library/ exe/ fspx/ bvh/` sub-corpora; recipe version unchanged, so every old key is still valid).

| corpus:stage | total | built (ok) | not built | failed (status) |
|---|---:|---:|---:|---|
| bvh:cs | 52 | 52 | 0 | 0 |
| exe:ps | 11 | 11 | 0 | 0 |
| exe:vs | 1 | 1 | 0 | 0 |
| fspx:cs | 27 | 27 | 0 | 0 |
| library:cs | 2,683 | 2,683 | 0 | 0 |
| main:cs | 2,689 | 2,689 | 0 | 0 |
| main:gs | 195 | 0 | 0 | cross_fail 195 |
| main:ms | 9,282 | 9,282 | 0 | 0 |
| main:ps | 12,101 | 12,101 | 0 | 0 |
| main:vs | 2,236 | 2,236 | 0 | 0 |
| **all** | **29,277** | **29,082** | **0** | **195** (all 195 geometry shaders: no Metal stage) |

Real wall time of the resumed run: 4 h 20 min (15658 s) (start `runs/main/final_batch_start.epoch`, end `runs/main/final_batch_end.epoch`),
the run was at 3 jobs, lowered to 2 or 1 through the jobs file for about 1.5 h while my own Metal work (mesh route build 2 jobs, sweeps) ran; `results.jsonl` rows appended in
this run: 9,429 (5,988 compiled, 3,441 cache hits). Failures other than the 195 geometry shaders (no Metal stage, `cross_fail`): 0.

The built fraction per bucket that round 1's review flagged (rows counted as passing without having been built):
ps atomics/MSL 3.1 bucket, vs subgroup (lane route) bucket and cs atomics are now built together with everything
else: main ps 12,101, main vs 2,236, main cs 2,689 built rows, 0 failures among them.

### Throughput: 1-job baseline (round 1 claim "no loss from parallelism")

144 shaders not yet built (seeded: 60 ps, 45 ms, 15 vs, 24 cs, none above 2 MB SPIR-V; list
`port/build/shaderc_msl/baseline/names.txt`), each run into a fresh store, alternating 1 and 3 jobs (`tools/baseline.sh`,
log `baseline/baseline.log`). 16 of the 144 rows are cache hits inside the sample (identical SPIR-V), so 128 compiles.

| run | jobs | wall s | shaders/h | tool-seconds summed | machine load at start |
|---|---:|---:|---:|---:|---:|
| 1 | 1 | 152.5 | 3,400 | 155.5 | 12.2 |
| 2 | 3 | 61.1 | 8,490 | 177.2 | 16.0 |
| 3 | 1 | 185.2 | 2,800 | 189.9 | 18.9 |
| 4 | 3 | 64.6 | 8,030 | 187.9 | 22.0 |

3 jobs give 2.5x (run 1 to 2) and 2.9x (run 3 to 4) the throughput of 1 job on the same shaders: 83-96% of linear, per-shader tool
time +14% and -1% (the load changed between runs 1 and 3). So the round 1 statement "no measurable scaling loss at 4"
is not shown; at 3 jobs under this load the loss is 4-17%. The 10,435 shaders/h figure of round 1 stands as a 4-job,
ps/ms/vs-mix number. During this round the machine carried 10-42 load from other workers; the resumed run compiled 5,988 shaders in 15,642 s of batch wall time (1,378 per hour; the library compute shaders of 4-5 MB SPIR-V,
25-30 s each, dominate the tail), far below the baseline rates.

## R3.2 Meshlet split as a SPIR-V transform (item 2)

### Why it is feasible at SPIR-V level

The translator's mesh shaders compute every output into per-lane registers (lane t holds vertex t and primitive t), call
`OpSetMeshOutputsEXT(V, P)` after a workgroup barrier, then store lane t's outputs at index t (vertex outputs guarded by
`t < V`, `PrimitiveTriangleIndicesEXT` and the cull flag guarded by `t < P`). `tools/mesh_split.py` keeps the program and
rewrites only that epilogue:

- **Object stage** (a SPIR-V `TaskEXT` module generated per chunk count, one library per chunk count, shared by every
  shader): one thread per original group, writes the original `WorkgroupId` and `NumWorkgroups` to a 24-byte
  `TaskPayloadWorkgroupEXT`, launches `chunks` mesh groups.
- **Mesh stage**: `WorkgroupId`/`NumWorkgroups` of the program come from the payload (loads and access chains of the two
  builtins are redirected); the real `WorkgroupId.x` is the chunk number. Output arrays are retyped to `vmax` (per-vertex)
  and `pmax` (per-primitive) entries and `OutputVertices/OutputPrimitivesEXT` set to them. Before `SetMeshOutputs`: every
  lane publishes its primitive (the three 7-bit indices and a valid bit, from a copy of the pure instructions that
  compute the stored triple); lane 0 walks the P primitives in order keeping a per-vertex tag, cuts a new chunk when
  the next primitive would take the current chunk past `vmax` distinct vertices or `pmax` primitives, and for the chunk
  this group has the number of renumbers its vertices in first-use order and records each primitive's new triple. After a
  barrier `SetMeshOutputs(vertices of this chunk, primitives of this chunk)`; the vertex lane stores to its slot (a vertex
  used by two chunks is stored by its lane in both groups, because every group runs the whole program), primitive lane t
  stores the remapped triple and its cull flag. Vertex/primitive conditions are replaced by "has a slot in this chunk".
- A vertex index the original program leaves unwritten stays unwritten; a primitive past the last chunk is not emitted
  (see "chunk bound" below).
- Anything that does not match the expected epilogue (one `SetMeshOutputsEXT`, local size 128x1x1, the lane index from
  `LocalInvocationIndex`, stores indexed by it) raises `SplitError`: 0 of the 1,135 raised.

Cost: every chunk group runs the whole program (`chunks` times the original) plus lane 0's walk (about 128 loop trips).
Metal's mesh limit is on vertices (and a little on primitives: 19.75 B each, 3 B index + flags); measured with Metal's own
error text: `size = vmax * 16 * ceil(scalars / 4) + pmax * 19.75`.

### Chunk count and vmax (per shader, in the manifest)

`mesh_route.py build` compiles the split variant into the store with a vmax from the size model (`mesh_fit` scalars),
creates the Metal pipeline from the store's libraries, and on Metal's "Total mesh size (S)" refusal derives the largest vmax
that fits and retries (pmax 128, then 64): 1,106 of 1,135 fit on the first try, 25 on the second, 4 needed 3-4.
Result for the 1,135: pmax 128 for 1,134 and 64 for 1; vmax from 64 to 127 (366 at 64, 461 at 100 or more, 18 at 127; median 82);
`chunks` = 2 when vmax >= 90 (499 shaders), else 3 (636 shaders). The mesh library does not depend on the chunk count (only the
object stage does), so `runs/main/split_objects.tsv` lists object libraries for 1..7 chunks and a dispatch may choose more.

**Chunk bound (stated, not hidden):** a meshlet whose primitives share vertices badly can need more chunks than the
manifest gives; the primitives past the last chunk are not emitted. CPU run of the generated walk (`tools/partition_emul.py`,
compiled from the production MSL), chunks needed per meshlet shape:

| shape (128 vertices unless noted) | vmax 64 | vmax 90 | vmax 100 | vmax 127 |
|---|---:|---:|---:|---:|
| strip (p, p+1, p+2) / fan / shuffled strip | 3 | 2 | 2 | 2 |
| clustered (16-vertex groups) | 2 | 2 | 2 | 1 |
| small (10 vertices) / V=64 random | 1 / 2 | 1 / 1 | 1 / 1 | 1 / 1 |
| random indices over 128 vertices | 5 | 3 | 2-3 | 1 |
| every primitive 3 far vertices (worst case) | 7 | 5 | 4 | 4 |

The theoretical bound at vmax 64 is 7 chunks for any input (>= 21 primitives per full chunk); the manifest's 2 or 3 covers
strips, fans, clusters and shuffled strips, not random or adversarial index order. Nothing detects an overflow at run
time (a counter would need a bound buffer); the adapter can raise the chunk count per dispatch from `split_objects.tsv`.

### Evidence

1. **Pipeline creation:** 1,135/1,135 split variants (object + mesh, 128-thread mesh groups) created Metal mesh pipelines
   (`meshsplit/split_rows.jsonl`, `meshsplit/sweep_split*.jsonl`); a first sweep with other settings is kept for the record.
   Unsplit, these shaders are refused by Metal ("Total mesh size" 33,280-63,488 B).
2. **Output comparison against the unsplit shader run as compute on the same input**
   (`tools/mesh_split_check.py`, `tools/mesh_run.mm`): the unsplit reference is the translator's `--mesh-compute` module
   (the same program as a compute kernel that writes counts, vertices and primitives to a buffer), built by this module's
   recipe; the split is run as a capture variant (every output store mirrored to a buffer, chunk bound 7) on the same patterned
   heap and push constants. Per group the multiset of triangles (three corners with position and every user parameter,
   plus the cull flag), the header counts and, for each triangle, the original vertex indices behind the new slots must be
   equal. Results: 7 distinct real shaders x 16 groups with V=94/P=84: all EQUAL (1,344 triangles per shader); 4
   with V=P=128: all EQUAL (2,048 triangles per shader). Files `meshsplit/eq12.jsonl`, `meshsplit/eq4_full.jsonl`.
   **Limit of this evidence:** on every heap pattern I could build, the primitive index words these shaders load are
   all zero (all triangles are (0,0,0)), and the vertex data of different lanes is identical, so the GPU comparison checks
   the plumbing (counts, header, cull flags, outputs, chunking by vertex count) but not the index remapping; the negative
   control (a build that writes a wrong second index) is not detected on this data (`meshsplit/mutant*.jsonl`, EQUAL).
3. **The remapping is checked on the CPU on the generated code** (`tools/partition_emul.py`: the lane-0 walk's MSL, extracted
   from the production build of a real shader, compiled as C++ and run on varied meshlets): 65,000 meshlets (strips,
   fans, random, shuffled, clustered, repeated/degenerate indices, V and P up to 128, vmax 64/90/100/127, 4 different real
   shaders incl. trimmed outputs), about 6.9 million triangles: every valid triangle emitted by exactly one chunk, no chunk
   over vmax/pmax, every emitted triangle's slots map back to its original vertices, slot -> vertex injective, 0 violations.
4. **Performance** (`--perf`, 1,024 groups, V=94/P=84 data, loaded machine, command-buffer GPU time): chunks=3/vmax=64
   split 11.4-22.2 ms against 2.9-5.5 ms for the unsplit shader as compute writing its output buffer (2.8-4.2x), for 4
   shaders (`meshsplit/perf.jsonl`). Not comparable as a frame cost: the compute run writes a buffer and draws nothing.

### The synthetic shader that hung the GPU (incident, cause not found)

To get meshlets with controlled indices I wrote `tests/synthetic_mesh/synth_mesh.glsl` (same epilogue shape; a transform
test with strips, fans, random, shuffled, clustered and repeated indices and a CPU-side expected set,
`tools/synthetic_check.py`). Run through the harness it ended with `kIOGPUCommandBufferCallbackErrorHang` four times
(split with and without capture, with Metal validation on, 1 group, and the **unsplit** shader as a plain mesh pipeline),
each started in a window where no gta6rt process existed and under a watchdog; the unsplit shader hangs too, so the hang is
independent of the transform. I stopped GPU runs of it after the 4th. Every run of the translator's real mesh shaders in the same harness (comparison, negative control, performance) completed without a hang. A hang caused by one process fails other processes' command buffers: if a title run of another worker failed
in that interval, this is a candidate cause. The shader itself remains in the tree, un-run; `tools/synthetic_check.py` is its driver.

## R3.3 Mesh-as-compute and the route for every mesh shader (items 2-3)

Route counts over all 9,282 mesh shaders (`mesh/mesh_route.json`, manifest column `mesh_route`; basis in the json):

| step (mesh_fit) | shaders | hw | split64 | mesh_as_compute |
|---|---:|---:|---:|---:|
| 0 fits as translated | 4,651 | 4,651 | 0 | 0 |
| 1 dead outputs dropped | 3,408 | 3,408 | 0 | 0 |
| 2 + component trim | 122 | 38 | 84 | 0 |
| 3 needs the split (hw refused at 128 vertices) | 1,051 | 0 | 1,051 | 0 |
| 4 over 124 unique scalars | 50 | 0 | 0 | 50 |
| total | 9,282 | **8,097** | **1,135** | **50** |

`hw` evidence: Metal pipelines created from the store's own libraries for 300 (round 1) + 2,811 (round 1) + 597 +
500 (this round: a random sample of the unmeasured step-0 shaders, 500/500 OK); step 2: 36 + 2 built, 49 + 35 refused; 0 refused
among steps 0 and 1; the other 3,851 step-0 shaders are by the size model, which matched 800 of 800 measured (300 + 500).

The 50 (review claim 3: "50 over the scalar limit even when split" was worded wrongly): all 50 have no pipeline-library record, so steps 1-2 were never
applied to them and the scalar count is the as-translated one; measured here: 39 of the 50 were refused by Metal at every vmax
(unique scalar count 125 for 23, 129 for 16; the other 11 were not swept, same model count). Route `mesh_as_compute` (`tools/mesh_msc.py`): the translator's `--mesh-compute` compute shader and the vertex shader
from `tools/mesh_compute_vs.py` (leonida's own generator), each built with the recipe (50/50 both). Contract (also in
`catalog.h`): dispatch the compute kernel with the ORIGINAL mesh grid (threadgroup size 128), the buffer address in push
dwords 36..37 (push block 152 bytes), one slot of `slot_bytes` per workgroup (linear workgroup id x + y*nx + z*nx*ny);
then one non-indexed draw of `groups * max_primitives * 3` vertices with the vertex library (same push block); a
primitive past the count or null is clipped by the vertex shader. Slot layout: 16-byte header (vertex count, primitive
count), vertices (position, then each param at its offset), primitives (three indices, null flag). Manifest columns
`msc_*`. Verified here: both libraries build, the compute kernel runs (it is the reference of the split comparison);
the vertex shader was not run on data and no pixel shader was paired with it.

Geometry shaders: 195 `GS_VoxelizeGeneric`, no Metal stage; the census (section 4) found them in no pipeline record or
logged pipeline; the manifest has no row for them and `runs/main/unsupported.tsv` names them, so a PSO naming one is
refused with a reason instead of looking like a missing build.

## R3.4 Compute shaders over 32 KiB of threadgroup memory (item 3)

The 4 whose LDS allocation is the full 32 KiB plus the wave64 exchange buffer (`%x_buf`, 2151 words): `tools/cs_xbuf.py`
moves `%x_buf` to a storage buffer (descriptor set 0 binding 29, one slice of 2151 words per workgroup indexed by the
linear workgroup id, the base kept in a Private variable because the accesses sit in helper functions): SPIR-V only, no
translator patch. All 4 validate (`spirv-val`), build, and create compute pipelines (static threadgroup memory 32,768 B, 1,024
threads); manifest `cs_route=x_buf_device`, `x_buf_words=2151`, `x_buf_buffer` = the `[[buffer(n)]]` of the scratch
(0 for these 4, push block 1). Runtime contract: bind `x_buf_words*4*groups_x*y*z` bytes at that buffer for every dispatch
(contents need not survive; an indirect dispatch needs the largest group count it can issue). The adapter's
`lds_bytes` pre-check must skip shaders with this route and the 24 `shrink_lds` shaders (their index.json `lds_bytes` is the
translated size, not what Metal sees).

Equivalence check (`tools/xbuf_check.py`): 6 random table-free wave64-emulated compute shaders built both ways, run on the same
heap, whole-heap digest compared: 6/6 equal, but only 1 of the 6 changes the heap on this data (`lens_flares_CS_ResetWorkQueue`), so this is
weak evidence for the transform on data; the 4 target shaders themselves were not run (no data for their tables).
Cost: every cross-lane exchange of the emulated wave64 becomes a device-memory round trip (not measured).

## R3.5 Compute pipeline sweep and the hung reviewer probe (item 4)

`tools/cs_sweep.py` builds each shader's Metal compute pipeline in a probe process with a watchdog (300-2,400 s) and records
the time: 1,811 manifest compute shaders (smallest metallib first, up to 41 s each; stopped there because the 1-3 MB ones take 30-55 s each)
+ 120 more drawn at random from the rest + the 11 metallibs above 3 MB (9 distinct builds): **1,942 distinct compute pipelines created,
0 refused, 0 timeouts.** The slowest are the huge kernels, 263-548 s (loaded): ShadowRenderTiledCascadesCBPPPC 263 s, ShadowRenderTiledCascadesAlphaCBPPPC 378 s, ScreenProbes_ActivateRays
453 s, ScreenProbes_ActivateProbesTarget 512 s, ScreenProbes_ActivateProbes 529 s, RTShadowTrace32TemporalHQ_OneOver2RPP_Tiled
548 s, RTShadowTrace32TemporalHQ_Tiled 530 s, RTShadowTrace32HQ_Tiled 422 s; the library copies of the same libraries
hit Metal's cache (0.01-0.02 s) or take as long (library/lib_cs_21514: 505 s). The slowest non-huge one: 55 s (RaytracingResolve family, 1-3 MB metallibs,
30-55 s each). The reviewer's probe options (`BindingInfo | BufferTypeInfo` reflection) were also tried on the 422 s one: 427 s.
So a pipeline build above 30 minutes is only plausible for one of the huge kernels on a machine several times more loaded
than here; the three of them in the round 1 manifest were RTShadowTrace32HQ_Tiled, RTShadowTrace32TemporalHQ_Tiled and
..._OneOver2RPP_Tiled. The reviewer did not record which shader hung and I could not reproduce a hang, so the attribution to
one of those three is by elimination, not observation. The huge kernels must be built off-thread (7-9 min) as the adapter's
builder threads do.

## R3.6 The 3 vertex shaders that hang the GPU (item 5)

`VS_Transform_PositionOnly_4e3f4a0e`, `VS_Transform_PositionOnly_f7bf2df9`, `VS_TransformEntityMask_99490227`
(`tools/vs_hang_run.py`, `tools/vs_lane_gen.py --stems`, `SHADERC_VS_LANE_HEAP_INT` in `tests/vs_lane_test.mm`; every run a
64-vertex draw, 60 s watchdog, only while no gta6rt process existed; rows in `vs_hang*.jsonl`).
The lane-route MSL has one data-driven loop (`for (;;)` with the translator's guard `_1546 < 65536u`): a per-vertex counter
against a limit word (`_275[21] >= _275[20]`) loaded from the constant table through a V# (base, stride, num_records);
each iteration reads buffer data (loads bounds-checked against num_records) and runs a matrix-vector body. With every heap
word set to the same value N:

| heap word | loop limit | 64-vertex draw, lane route | kernel route |
|---|---:|---|---|
| 1, 2, 4, 8 | tiny | runs (no timing line kept) | |
| 64 | 64 | 0.033-0.044 ms | 0.030-0.049 ms |
| 1,024 | 1,024 | 0.037-0.046 ms | 0.034-0.052 ms |
| 4,096 | 4,096 | 0.94-1.21 ms | 0.58-0.97 ms |
| 16,384 | 16,384 | 3.66-3.69 ms | 1.23-1.47 ms |
| 65,536 | 65,536 | 10.9-12.3 ms | 3.24-3.50 ms |
| 0x00100000, 0x3F000000, 0x3F800000, the float pattern of round 1 | 1M ... 1e9 | **GPU hang** (`kIOGPUCommandBufferCallbackErrorHang`, ~3.4 s watchdog) | not run for the constants; ran ok under the pattern |

So the cause is the loop limit, read from data: time grows with it (about 0.17 us per iteration for a 64-vertex draw);
limits of a million or more hang even though the guard caps them at 65,536 iterations, the same count that takes 11 ms at a limit
of exactly 65,536; I have not explained that difference (the limit word also feeds the V# num_records the loads are
bounds-checked against, so the two cases differ in how many reads are in range). It is not the lane-id lowering (the kernel route runs the same loop, 3.2 ms at 65,536; both routes
run the same SPIR-V). Real data supplies a small limit (bone / entity count). Which limit values real draws use is not known;
the translator's guard (65,536) is what makes a bad limit a hang instead of a longer loop: a smaller guard for these loops
(4,096 costs about 1 ms per 64 vertices) would turn a bad table into a visibly wrong draw instead of a device reset.
(My explanation of why the cap exit itself is slower than the data exit at the same trip count is not verified.)

## R3.7 Warm-up list and pipeline archive for the adapter (item 6)

Sources: `port/run/logs/r4pso-{a,b,c}.log` (census build `spike/r4-pso-census`: every graphics/compute PSO creation with state
and shader names, and per frame the PSO ids drawn/dispatched) and the `pipeline-compile-begin` lines. Outputs (this module):

- `warmup/boot_pipelines.json` (+ `.tsv`, the form the builder reads): ordered list; `tools/warmup_list.py`.
  Tier 1 = used in the boot window of all 3 runs, in first-use order (median seconds): `VS_Blit_6e5520d1 + PS_BlitColour_6e5520d1`
  (15.9-23.2 s), `%VVertexCxformEAlpha_dc4780ad` (34.4-45.8 s), `_VBatchVertexCxformEAlpha_bc8bd7de` (36.8-46.6 s), compute
  `library/lib_cs_01726` (29.2-41.9 s). Tier 2 = the first 120 other graphics creations of run a in creation order (blit, debug
  draw, Bink x5, default UI, Scaleform), deduplicated by (shaders, state). Tier 3 = the 268 compute programs the layer's warm-up
  compiled at boot, in log order. The census saw only 3 graphics PSOs and 1 compute program drawn in 88 s (the title
  stayed on the landing prompt); the later movie and first-run pages are not in any census log.
- The archive: `port/build/shaderc_msl/warmup-archive/` holds `gta6rt-<hash>.metalarchive` for arm64 and for x86_64 (the key
  contains the process architecture; the adapter host is x86_64), 11.4 MB each, 392 pipelines, built by
  `tools/warmup/warmup_build.cpp` through `gta6rt::gpu` (`open_pipeline_cache` + eager `create_render_pipeline` /
  `create_compute_pipeline`, private build `port/build/shaderc_msl-warmup-<arch>` via `tools/warmup/CMakeLists.txt`, which pulls the live
  `port/metal` by path). Cold: 392 created in 10.4 s (arm64) / 10.3 s (x86_64); warm: 392 of 392 from the archive, 0.14-0.15 s.
  The key contains `translator_version`: built with the string the adapter uses (`"shaderc_msl recipe 1"`, d3d12_metal_device.cpp).
  To use: `GTA6RT_METAL_ARCHIVE_DIR=port/build/shaderc_msl/warmup-archive`.
- **What makes it a hit:** the archive matches a pipeline descriptor exactly. Mine come from the logs: topology, render-target and
  depth formats, sample count, blend enable/factors; the input layout is inferred from the vertex shader's signature
  (float components, packed) because the logs do not carry the title's layout; depth test/stencil/raster state are defaults.
  If the adapter's descriptor for the same shaders differs (input layout, blend ops, depth state) it misses and
  compiles as before. The adapter can check cheaply: `Pipeline::from_archive()` on the first creations; the builder
  prints hit/miss counts. A better source is an adapter-side census of the descriptors it builds: give me that list
  (`G`/`C` TSV lines, see `warmup/boot_pipelines.tsv` header) and `warmup_build` makes the archive from it.

Coordination (files only): I read `port/d3d12_metal/STATUS.md` and the adapter's `d3d12_metal_device.cpp`/`metal_shaders.cpp`: it loads this
manifest and `catalog.h` (at the time 20,619 rows), refuses the routes `split64` / `mesh_as_compute` as "no Metal pipeline yet", opens its archive
with `translator_version = "shaderc_msl recipe 1"` in `GTA6RT_METAL_ARCHIVE_DIR` (default `build/d3d12_metal-<arch>/pipeline-archive`), and
builds shaders the store lacks through `tools/shaderc_msl.py`. What I provide is below; I wrote nothing under `port/d3d12_metal`.

Adapter-facing contract:

1. Manifest v3 (`runs/main/manifest.tsv`, 29 tab-separated columns; the catalog in `include/gta6rt_shaderc_msl/catalog.h`,
   `kApiVersion` 3, parses them). Columns 0-10 as before; 11-17 split variant (mesh metallib, object metallib, chunks, vmax,
   pmax, push buffer, tables); 18-25 mesh-as-compute (compute metallib, vertex metallib, their push buffers and tables, layout, params);
   26-28 `cs_route`, `x_buf_words`, `x_buf_buffer`. `mesh_route` is `hw`, `split64` or `mesh_as_compute` for every mesh row.
2. `split64`: create `MeshPipelineDesc{object = object_metallib/main0, mesh = split_metallib/main0, payload_bytes = 24,
   mesh_threads = 128, object_threads = 1}` and dispatch the ORIGINAL grid with `draw_mesh`/`dispatch_mesh`; buffer indices
   (push, tables) are the mesh function's: `split_push`, `split_tables`.
3. `mesh_as_compute`: contract in R3.3.
4. `cs_route=x_buf_device`: R3.4.
5. `runs/main/unsupported.tsv`: shaders with no path (GS): refuse the PSO with the stated reason.

## R3.8 Not done, risks, next steps (round 3)

- Compute pipelines were created for 1,942 of the 5,451 compute shaders in the store (the rest compile to metallibs; a pipeline
  build was not tried for them); no vertex/pixel pipeline with the title's real input layouts and formats was created here
  (the adapter creates those).
- No translated pixel, mesh or compute shader was compared with console output; the split is compared with its own unsplit
  program (R3.2), on data whose index words are degenerate on the real shaders (the CPU run of the generated walk covers
  the index logic). The mesh-as-compute vertex shader and the 4 x_buf compute shaders were not run on data. `shrink_lds`
  (24 shaders, review claim 10) is still unchecked against LDS use on data.
- A split meshlet that needs more chunks than the manifest's `split_chunks` loses its last primitives silently (chunk bound,
  R3.2). Overflow detection needs a diagnostics binding from the adapter; raising the chunk count per dispatch needs no new library.
- 3,851 step-0 `hw` mesh shaders are by the size model (800/800 measured agree); the first pipeline creation shows a miss.
- Metal refusals the adapter reported that are not mine to fix here: dual-source-blend pixel shaders without a second output
  (121 of the first 400 mesh PSOs it probed) and mesh PSOs with conservative rasterization.
- The warm-up archive hits only for descriptors equal to mine (R3.7); the census logs predate the movie and first-run pages.
- The synthetic mesh shader's hang is unexplained (R3.2); the vertex-shader hang matrix hung the GPU 12 times by design.
- Next, ranked: (1) adapter builds `split64` and `mesh_as_compute` pipelines from the manifest and logs chunk-bound misses on
  real meshlets (a real index buffer replaces my data limits); (2) an adapter-side descriptor census to rebuild the archive;
  (3) choose the translator's loop guard for the three transform vertex shaders (R3.6) or leave it; (4) run the 4 x_buf shaders
  and the mesh-as-compute vertex shader on real data; (5) pipeline-create the remaining 3,509 compute shaders in a background
  sweep (about 30 s each for the RaytracingResolve family).


## Module

| path | what |
|---|---|
| `tools/shaderc_msl.py` | one shader: SPIR-V pre-passes, SPIRV-Cross, MSL fix-ups, `metal -c` (timeout, `-O0` retry), `metallib`, content key |
| `tools/spv.py` | SPIR-V reader and the pre-passes (`split_bindings`, `lower_vertex_lane`, `drop_outputs`, `trim_outputs`, `shrink_lds`) |
| `tools/batch.py` | resumable parallel driver (at most 4 processes), ordering, summary, manifest |
| `tools/verify_bindings.py` | binding check by Metal pipeline reflection against index.json |
| `tools/vs_lane_gen.py`, `tests/vs_lane_test.mm`, `tools/vs_lane_run.py`, `tests/vs_lane_identity_test.mm` | vertex subgroup routes run on data |
| `tools/pipelines.py`, `tools/mesh_fit.py`, `tools/mesh_pso.py` | pipeline pairing, mesh output steps (model), mesh steps with real pipelines |
| `tools/gs_census.py` | geometry-shader census |
| `tools/cs_check.py`, `tools/huge_cs.py`, `tools/soft_f64.metal`, `tests/soft_f64_test.mm` | compute shaders at Metal limits |
| `tools/out_types.py`, `tools/output_variants.py`, `tests/outvar/` | pixel output-type variants (round 8): pass, corpus scan / rebuild / overlay, render test |
| `src/catalog.cpp` | manifest reader (`gta6rt_shaderc_msl` static library, C++20) |
| `patches/` | translator / design proposals for what this module cannot fix |

Build: `cmake -S port/shaderc_msl -B port/build/shaderc_msl-arm64 -G Ninja && ninja -C port/build/shaderc_msl-arm64 -j3`
(configured and built here for arm64 and x86_64). The corpus tools are custom targets (`shaderc_msl_batch`,
`shaderc_msl_verify_bindings`, `shaderc_msl_mesh_fit`, `shaderc_msl_mesh_pso`, `shaderc_msl_gs_census`,
`shaderc_msl_cs_check`, `shaderc_msl_pairs`); outputs go to `port/build/shaderc_msl/` and are reproducible from them.
Tests (`ctest`): `shaderc_msl_soft_f64`, `shaderc_msl_vs_lane` (40 corpus vertex shaders), `shaderc_msl_vs_lane_identity`,
`shaderc_msl_catalog` (skips with 77 when the manifest is absent). ctest runs all four with
`MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` (since review round 2).

Integrator line for `port/CMakeLists.txt`: `add_subdirectory(shaderc_msl)` (target `gta6rt_shaderc_msl`; macOS only;
tests are off unless configured standalone or `-DGTA6RT_SHADERC_MSL_TESTS=ON`).

## Recipe (version 1)

1. SPIR-V pre-passes: `split_bindings` always; `lower_vertex_lane` for vertex shaders that load the subgroup lane id;
   `drop_outputs` + `trim_outputs` for mesh shaders with a pairing-derived live set; `shrink_lds` for compute shaders
   over 32 KiB whose RSRC2 allocation fits.
2. `spirv-cross --msl --msl-version 30100 --msl-argument-buffers --msl-argument-buffer-tier 1
   --msl-device-argument-buffer 1..29`.
3. MSL fix-ups: local `gl_CullDistance` (vertex shaders that write cull distances), strip `raster_order_group` from
   argument-buffer members (Metal rejects it there), `soft_f64` (Float64 shaders), `noinline_hot_helpers` (huge
   kernels whose forced inlining would add a million SPIR-V words or more), mesh vertex struct sorted by alignment.
4. `metal -c -std=metal3.1 -w` (600 s, then one `-O0` retry), `metallib`.

Content key = SHA-256 over the SPIR-V bytes, translator fingerprint (`shards.json`, `translation_sources.sha256`),
the recipe dict, tool versions (`spirv-cross --revision`, `metal --version`) and every pre-pass parameter. Output
`port/build/shaderc_msl/cas/<k[:2]>/<k>.metallib` + `<k>.json` (the row: timings, peak child RSS, binding plan).

## 1. Binding fix (`split_bindings`)

The S0.4 recipe gives every set-0 binding to one argument buffer `spvDescriptorSet0`, and SPIRV-Cross numbers the
members by binding, so different tables land at the same offsets (port/metal STATUS). The pre-pass rewrites each
`DescriptorSet 0, Binding b` decoration to `DescriptorSet 1+b, Binding 0`. With `--msl-device-argument-buffer 1..29`
each contract binding becomes its own argument buffer `spvDescriptorSet{1+b}` at `[[buffer(1+b)]]` with one member at
offset 0; the push block takes the first free index after them (taken from the plan, not fixed).

Second finding from the check: runtime-sized descriptor arrays (heap-indexed image arrays, e.g. `texture3d<uint,
access::write>` tables) cannot live in a tier-1 argument buffer. SPIRV-Cross passes them as a plain
`device const void* spvDescriptorSet{1+b}Binding0 [[buffer(n)]]` (an array of texture handles). The plan and the
manifest now carry them in their own column (`descriptor_arrays`, binding:buffer); the backend must bind a buffer of
resource IDs there, not an argument-buffer struct. Before this fix the manifest did not list them at all.

Verification (`tools/verify_bindings.py`, seed 7101): 600 shaders, one per distinct (stage, binding set) signature
(75) plus random fill to vs 130, ps 170, cs 130, ms 150, gs 20. Each built with the recipe and with the unmodified
recipe; Metal pipeline reflection (`MTLPipelineOptionBindingInfo | BufferTypeInfo`) compared with index.json and with
the binding plan parsed from the MSL entry point. Mesh shaders used their batch options (dead-output lists).

| stage | n | pipelines reflected | split recipe correct | unmodified recipe: one buffer with overlapping offsets |
|---|---:|---:|---:|---:|
| vs | 130 | 130 | 130 | 1 of 63 reflected (others fail SPIRV-Cross: subgroup builtins) |
| ps | 170 | 170 | 170 | 147 of 170 |
| cs | 130 | 130 | 130 (32 with descriptor-array buffers) | 119 of 129 |
| ms | 150 | 127 | 127 | 22 of 72 |
| gs | 20 | 0 (no Metal stage) | — | — |
| all | 600 | 557 | **557 / 557** | 289 |

"Correct" means for every shader: every reflected table is one of its index.json bindings, at the buffer index the
plan says, with all members at offset 0; descriptor-array buffers at the plan's index; the push block found with
index.json's size; the MSL plan equals reflection. 1,780 tables and 65 descriptor arrays checked. 85 shaders declare
bindings Metal does not reflect; for all 85 the SPIR-V never uses those variables through a pointer operand (load,
store, access chain, image texel pointer, atomics, copy, call), i.e. they are dead in the shader, so the backend may
leave them unbound. The 23 ms without a pipeline are mesh-limit failures (20 step 3 of the mesh table, 3 step 2;
section 3). Run times: 520 s compile (4 threads), 2,073 s reflection of 580 rows (one probe process).

Not covered: argument-buffer contents (what the backend writes into each table) and root-signature semantics; only
the layout is checked.

## 2. MSL 3.1 and vertex shaders with subgroup operations

**MSL 3.1:** the recipe is `--msl-version 30100` with `-std=metal3.1` for every shader (one std, deployment floor
macOS 14). That removes the storage-image-atomics bucket (spike/s5.2: 1,037 shaders); in the batch, 0 shaders fail
with that message (table in section 7).

**Vertex shaders that use subgroup operations (spike/s5.2: 1,252).** SPIRV-Cross refuses the subgroup lane builtin in
a vertex function. Two routes were built and run on data:

- *lane* (chosen): SPIR-V pre-pass `lower_vertex_lane` replaces the `SubgroupLocalInvocationId` input by a Private
  variable set at entry to `OpGroupNonUniformIAdd ExclusiveScan 1` (MSL `simd_prefix_exclusive_sum(1u)`) and
  `SubgroupSize` by 32. SPIRV-Cross then accepts the shader as an ordinary vertex function. This is what a "small
  SPIRV-Cross patch" would produce (a vertex function using simd ops), without patching SPIRV-Cross.
- *kernel*: `--msl-vertex-for-tessellation` (the vertex shader becomes a compute kernel writing `main0_out` to a
  buffer, then a pass-through draw).

Tests, all on this GPU:

1. `tests/vs_lane_identity_test.mm` (ctest): is `simd_prefix_exclusive_sum(1)` the hardware lane index in a vertex
   function? It is iff the active lanes of each vertex SIMD group are 0..n-1. 12 draw shapes (triangles 3,000 /
   3,001 / 37, rasterization off, strip 4,099, points 5,000, lines 998, instanced 96x70 and 33x9, indexed shuffled,
   indexed with reuse 6,000 of 1,000, sparse indices): **12/12 pass**; every SIMD group's ballot is contiguous from lane
   0, `simd_shuffle(vid, lane) == vid` for every vertex. Measured on the way: vertex SIMD groups are often partial
   even in the middle of a draw (16..32 active lanes; 1..32 with instancing), and indexed draws with repeated indices
   ran one invocation per index (6,000 for 6,000 indices of 1,000 vertices), i.e. no post-transform reuse here.
2. `tests/vs_lane_test.mm` over every corpus vertex shader that uses the lane id and needs no descriptor tables:
   **640** of the 1,252 (`vs_lane_gen.py`; the other 612 need table setup the harness does not have). Each shader
   runs as the lane vertex function and as the kernel, on 3,000 vertices with hashed attributes and a 1.1 GiB
   patterned heap behind the push-block pointers; outputs are compared per `main0_out` member by name (the two
   routes lay the struct out differently: the kernel route omits SPIRV-Cross's `user(clipN)`/`user(cullN)` copies,
   which it leaves unwritten). Controls: lane route twice (determinism), index-shuffled draw, kernel at threadgroup
   64 and 32, and a mutant lane route with `lane -> 31 - lane`.

   | result (640 shaders) | count |
   |---|---:|
   | outputs identical, lane vs kernel | **635** |
   | differ; output depends on SIMD-group composition (the reversed-lane mutant also changes it) | 3 (`VS_OctaFire_e6901d4b`, `VS_OctaVsplitFire_e6901d4b`: 2 words on 1,488 of 3,000 vertices; `VS_FillingMeshToBoatHullAtlas_f26af053`: position on 1,395) |
   | lane route: GPU hang (`kIOGPUCommandBufferCallbackErrorHang`) | 2 in the final run; 3 distinct over 5 full runs (`VS_Transform_PositionOnly_4e3f4a0e`, `_f7bf2df9`, `VS_TransformEntityMask_99490227`) |
   | kernel route: GPU hang | 0 (in all runs) |
   | lane nondeterministic / kernel threadgroup-size dependent | 0 / 0 |

   For the 3 composition-dependent shaders the reversed-lane mutant changes the output too (`FillingMeshToBoatHullAtlas`
   multiplies the lane id into a buffer address; the two Octa shaders were not traced further). No route reproduces the title's 64-lane AMD waves: the kernel groups 32
   consecutive vertices, the vertex function 16..32 hardware-chosen ones. Both are valid groupings; neither is
   bit-exact to the console for these 3.

   The hangs are not caused by the lowering: with the lane id replaced by the constant 0 (no simd op left from the
   pass) the same two shaders still hang 3/3 in the vertex stage; with the lowering they hang 7/8 and 8/8 when run
   alone. Both contain a translator loop capped at 65,536 iterations that the synthetic heap data drives to the cap
   (one vertex takes about 20 ms in either route). The kernel route ran the same work without a hang. Whether real
   title data reaches that loop count is not known.

   GPU time over 262,146-vertex draws, sum over the 636 shaders that ran: lane 2,316 ms, kernel 3,500 ms
   including the pass-through draw (kernel alone is close to lane; the second pass costs the rest).

**Decision:** the lane pre-pass (vertex function). It gave identical outputs to the kernel route on 635 of 640, the
3 differences are grouping-dependent by construction, it needs no vertex-pulling design, no SPIRV-Cross patch and no
extra pass, and it is 34% cheaper on the large draws. Open: 3 shaders hang the vertex stage on synthetic data
(independent of the lowering); `vs_route=kernel` stays available per shader in the recipe if real data hangs them
too. The SPIRV-Cross patch was not built: it would emit the same vertex function.

## 3. Mesh output limits

> Round 3 note: the "not implemented" statements below about step 3 and the 976/926 unpaired shaders are superseded by
> R3.2-R3.3 (the split is implemented; all 1,135 shaders that need it built pipelines).

Metal rule (spike/s5.2, checked there on 400 real pipelines): mesh size = declared vertices x per-vertex bytes must
be at most 32,768, and at most 124 unique scalars. All 9,282 mesh shaders declare 128 vertices / 128 primitives.

Live outputs come from pairing (`tools/pipelines.py` over the title's pipeline library; `tools/mesh_fit.py`): for a
mesh shader, the union of the input locations (and the highest component read) of every pixel shader any library
record pairs it with; a record with no pixel shader means only position is live. 6,432 pixel shaders were analysed.
3,655 of the 4,631 over-limit mesh shaders appear in records; 976 appear in none, so nothing offline says what reads
them.

Steps, each applied only to what is still over a limit. "Model" is `mesh_fit.py`'s prediction (its scalar count
equals spike/s5.2's for all 9,282); "measured" is a real Metal mesh pipeline from the recipe's own metallib
(`tools/mesh_pso.py`).

| step | model: rescued | measured with real pipelines | remaining over a limit (model) |
|---|---:|---|---:|
| 0 as translated | 4,651 fit | 300/300 of a seeded sample build | 4,631 |
| 1 dead-output elimination (`drop_outputs`) | 3,408 | **2,811 of 2,811 measured build** (597 not reached before the run was stopped) | 1,223 |
| 2 component trim + struct sort (`trim_outputs`, `pack_mesh_struct`) | 122 | 85 measured: **36 build, 49 fail** on size (33,280-38,400 B: the model under-counts float2/float members) | 1,101 (model); about 1,170 if the measured step-2 rate (36 of 85) holds |
| 3 meshlet split to 64 vertices / 64 primitives | 1,051 | shape check on a seeded sample of 200 of steps 3+4: **191/191 step-3 build** with the declaration at 64/64 (body not split; see below) | 50 |
| 4 left for mesh-as-compute | 50 (all > 124 unique scalars even after steps 1-2) | 9/9 in the sample fail at 64/64 ("unique scalar count 125/126 exceeds 124") | — |

Also measured: all 3,147 mesh pipelines that built in this pass have the split binding layout correct by reflection.

What each step is, and the limits:
- Steps 1-2 are SPIR-V passes in the recipe; the batch applies them from `mesh/mesh_fit.jsonl`. A variant built for
  live set L is valid only with pixel shaders whose inputs are within L; the library pairs are known offline, a pipeline
  created at run time with another pixel shader needs a new variant (`patches/mesh_outputs.md`). For the 976
  unpaired shaders this can only happen at pipeline creation.
- Step 3 is not implemented: the check only shows Metal accepts the 64/64 shape for these outputs. A correct split
  needs the translator to emit two 64-vertex halves (design in `patches/mesh_outputs.md`). 926 of the 1,051 step-3
  shaders are unpaired: for them dead-output elimination at pipeline creation may still help first.
- The manifest column `mesh_route` marks every mesh shader `hw` (builds as is or after steps 1-2),
  `split64` (needs the split; until it exists: mesh-as-compute) or `mesh_as_compute`; step-2 shaders whose pipeline
  failed are marked `split64`.


## 4. Geometry shaders: census (`tools/gs_census.py`, `port/build/shaderc_msl/gs/gs_census.json`)

Question: is any of the 195 `GS_VoxelizeGeneric` shaders used by a pipeline the title creates (a fork says unused)?

| evidence | result |
|---|---|
| title pipeline library (`shaders.rpf` zlib part, own reader `tools/pipelines.py`): 25,471 graphics + 2,693 compute records, programs resolved to carved containers by HASH digest (21,509 of 21,522 resolve) | **0 of 195** GS referenced. Stage slots used: ps 24,111, vs 13,409, ms 12,062, slot 6: 2. |
| the family around them | `VS_VoxelizeGeneric` (195, the two-payload VS built as export stage for the GS) 0 in records; `PS_VoxelizeVisiblity` (301) 0 in records; `EntityCoarseVoxelization` CS: 1 of 1 in records |
| title runs (`port/run/logs`, 5 logs with `pipeline-compile-begin`, 2,314 lines) | 430 distinct shaders compiled at run time (424 library cs, 3 vs, 3 ps; 2 of them exe-embedded); 0 GS |
| runtime PSO refusals in the vk-r3/r4/r5 runs (about 59,340 graphics PSO creations each, 54,433 created) | refusal reasons logged: mesh shader (2,930 + 628), depth bounds (672 + 9), rectangle list needs `geometryShader` (400 + 393, the console RECTLIST topology, not a title GS). `port/d3d12_vulkan` refuses a PSO with a GS stage on a device without `geometryShader` with its own message ("geometry shaders need the Vulkan geometryShader feature"); that message occurs in **0** of the logs. About 900 graphics failures per run carry no refusal reason, so they are not covered. |
| executable strings | 0 hits for `GS_VoxelizeGeneric`, `VS_VoxelizeGeneric`, `PS_VoxelizeVisiblity` (1 for `Voxeliz`, 1 for `EntityCoarseVoxelization`) |

Open: 2 library records use stage slot 6 (one program, 21469, plus VS 21468 and PS 21467); none of the three has a
carved source and slot 6 is not identified (leonida's shader_library.md says the same). If slot 6 were a geometry
stage, that pipeline's GS is not among the 195.

Conclusion from this evidence: the 195 carved GS are referenced by no library pipeline and by no pipeline the title
compiled or tried to create in the logged runs. That supports the fork's claim for the library and the logged scenes;
it does not prove that no code path creates a GS pipeline from the containers directly. They are built by nothing in
this toolchain (no Metal stage); the batch records them as `cross_fail`.

## 5. Compute shaders at Metal limits

> Round 3 note: the 4 shaders "needing the translator patch" are fixed by a SPIR-V transform (R3.4); the 7 huge kernels'
> pipeline builds were measured again (R3.5).
 (`tools/cs_check.py`, `port/build/shaderc_msl/cs_check/cs_check.jsonl`)

Each built with the batch recipe and options into the shared store, then a compute pipeline built (one at a time,
1,200 s timeout).

**Threadgroup memory (all 28 cs with index.json `lds_bytes` > 32,768).** The translator declares an 8,192-dword LDS
array for every shader plus the wave64 exchange buffer `%x_buf`. SPIR-V pass `shrink_lds` cuts the LDS array to the
program's own allocation (FSSM RSRC2 `LDS_SIZE`, read from the carved DXBC) and redirects accesses at or past it to
two sink words (reads from a word nothing writes, writes and atomics to another), which matches RDNA2 behaviour for
out-of-allocation LDS accesses only up to the read value (Metal does not zero threadgroup memory, so a read past the
allocation returns an unspecified value instead of 0; a correct program never does this). It is applied when
allocation + `%x_buf` fits 32 KiB.

| | count |
|---|---:|
| over 32,768 B as translated (spike/s5.2: all fail at PSO) | 28 |
| `shrink_lds` applied, pipeline built | **24** (static threadgroup memory 17,472-31,376 B after the pass) |
| left: allocation is the full 32 KiB and 1,024 threads, so `%x_buf` (8,604 B) has no room | 4 (`*vfx_triangleClip_CS_CollectTriangles*` x2, `*vfx_proj_decal_hit_detection_CS_ComputeHitDetection*Results` x2; 41,372 B) |

The 4 need the translator change in `patches/x_buf_device_memory.md` (exchange buffer in device memory, binding 29,
runtime contract written there). `--max-shared-memory` cannot help them: it shrinks the LDS array, which here is the
program's real 32 KiB.

**fp64 (5 cs, all `water_shading_CS_TransmissionVolumetrics*`).** MSL post-pass `soft_f64` replaces `double` by
`spvSoftF64` (`tools/soft_f64.metal`: IEEE binary64 add, sub, negate, compare, isnan/isinf, f64->f32 in 64-bit
integer code; these are the only f64 operations the 5 use). **5/5 compile and build a pipeline** (`metal -c`
3.5-25.9 s, pipeline 1.6-18.3 s). `tests/soft_f64_test.mm` (ctest) runs the library on the GPU against the CPU's
IEEE results: 4,194,304 cases including 60,726 NaN results and 268,879 subnormal sums, 0 mismatches in add, sub,
f64->f32 and compares (3.3 ms GPU). Not run: the 5 shaders on data.

**Huge compute shaders (the 7 with no pipeline in 300 s in spike/s5.2).**

| shader (SPIR-V MB) | `metal -c` | peak RSS | pipeline (as translated) | with `noinline_hot_helpers` |
|---|---:|---:|---|---|
| `Artdirectionalshadows_CS_RTShadowTrace32HQ_Tiled` (13.0) | 241.8 s | 1.5 GB | **built, 385.5 s** | pass not applied |
| `Irtdirectionalshadows_CS_RTShadowTrace32TemporalHQ_Tiled` (13.3) | 221.3 s | 2.0 GB | **built, 384.8 s** | pass not applied |
| `Urtdirectionalshadows_CS_RTShadowTrace32TemporalHQ_OneOver2RPP_Tiled` (13.6) | 242.9 s | 2.3 GB | **built, 384.0 s** | pass not applied |
| `Rcascadeshadows_rendering_CS_ShadowRenderTiledCascadesAlphaCBPPPC` (9.1) | 340.7 s | 0.9 GB | **built, 362.9 s** | pass not applied |
| `Hindirect_diffuse_lighting_CS_ScreenProbes_ActivateRays` (15.9) | > 600 s, `-O0` 5.8 s | 3.8 GB | none in 1,200 s (`-O0` library) | `metal -c` 526.8 / 438.6 s, **built, 347.3 / 339.3 s** |
| `Jindirect_diffuse_lighting_CS_ScreenProbes_ActivateProbes` (25.6) | 392.8 s | 5.9 GB | none in 1,200 s | `metal -c` 80.2 / 131.8 s, **built, 469.3 / 485.8 s** |
| `Pindirect_diffuse_lighting_CS_ScreenProbes_ActivateProbesTarget` (25.4) | 385.7 s | 3.4 GB | none in 1,200 s | `metal -c` 80.3 / 62.1 s, **built, 442.2 / 432.5 s** |

(noinline column: first `tools/huge_cs.py`, then the recipe itself through `cs_check.py`; both while other jobs ran,
which is why the same build differs by up to 2x.) So 4 of the 7 just needed more than spike/s5.2's 300 s, and the other 3 build once SPIRV-Cross's forced inlining of
their 4-5 format-decode helpers (3,281 call sites each in J/P, 1,890 in H) is undone. That is the MSL pass
`noinline_hot_helpers` (now in the recipe; condition in `patches/huge_cs.md`). **7/7 build a pipeline**, at
339-486 s each (cold, one at a time, other compile jobs running): these must be built off-thread at load into a
binary archive. `-O0` is harmful here (it moves all optimisation into the device compiler: H's `-O0` library compiled
in 5.8 s and its pipeline did not build in 1,200 s); the batch still has the `-O0` retry after a 600 s timeout, and
in this batch it fired once (H, before the pass existed). Not run: these kernels on data (the
runtime cost of real calls instead of inlined helpers is unknown).


**Translator / runtime proposals:** `patches/x_buf_device_memory.md` (4 LDS shaders), `patches/huge_cs.md` (huge
kernels: outlining, `noinline`, build policy).

## 6. Batch driver and throughput

> Round 3 note: the run described below stopped at 19,852 shaders; it was resumed and finished in round 3 (R3.1). The "at most 4
> processes" driver is now at most 3, the cs mean/sum rows below include superseded rows (review claim 5: the files
> give mean 8.68-8.74 s, sum 15,964-16,067 s, max 445 s for the round 1 compute rows), and the claimed order
> (log shaders first) was only added after the first session (review claim 6): UI shaders were built first, the
> library/exe compute shaders after about 15,000 others.
 (`tools/batch.py`, `port/build/shaderc_msl/runs/main/`)

- Process pool of at most 4 workers (`--jobs`, capped at 4); each worker runs one shader at a time through
  `compile_one` (so at most 4 tool processes). Resumable two ways: the content-addressed store skips any shader whose
  key exists (recomputing keys costs about 0.01-0.03 s per shader), and `--fast-resume` skips names already in the
  run's `results.jsonl`. Killed tool processes (signal) are not cached. Per-shader row: pre-pass, SPIR-V-Cross,
  `metal -c`, `-O0`, `metallib` seconds, peak child RSS, binding plan. Timeouts 300 s (SPIRV-Cross) and 600 s
  (`metal -c`, then one `-O0` retry).
- Corpora: the main 26,503 plus `library/` (2,683 cs: the pipeline-library builds the runtime actually compiles),
  `exe/` (12), `fspx/` (27), `bvh/` (52), named `<dir>/<name>` as the runtime logs name them.
- Order: (1) the 430 shaders named by `pipeline-compile-begin` in the title runs' logs, in first-seen order (the
  only pipeline-creation order available: 424 library cs from the warm-up, then UI/exe draws); (2) UI (Scaleform
  `V*`/`F*`, 1,328), blit (99), movie (Bink, 15); (3) pipeline-library records in record order (graphics vs/ms/ps,
  then compute); (4) the rest.
- Outputs: `runs/main/manifest.tsv` (v2: name, key, stage, entry, metallib, push buffer, tables binding:buffer,
  vertex-as-kernel, passes, descriptor arrays binding:buffer, mesh route), `manifest.json`, `summary.json`;
  `src/catalog.cpp` reads the TSV (`tests/catalog_test.mm` loads all 19,852 rows, 589 of them `#`-prefixed names,
  and builds 6 first-scene UI/blit/Bink pipelines from it: 6/6, 0 plan mismatches; see Review response round 2).

**Run (this session plus the earlier one of this module), stopped at 13:58:** 19,852 shaders built, **0 failures**
(the two earlier failures, a vertex shader writing cull distances and one `metal` killed by a signal, were fixed
and rebuilt).

| group | built / total | job seconds | mean | median | p95 | max |
|---|---:|---:|---:|---:|---:|---:|
| main ps | 8,993 / 12,101 | 9,700 | 1.08 | 0.46 | 4.33 | 17.1 |
| main ms | 7,156 / 9,282 | 8,172 | 1.14 | 0.55 | 5.16 | 19.3 |
| main vs | 1,438 / 2,236 | 428 | 0.30 | 0.09 | 1.02 | 3.7 |
| main cs | 1,839 / 2,689 | 16,727 | 9.10 | 2.41 | 28.97 | 617 |
| main gs | 0 / 195 (no Metal stage) | | | | | |
| library cs | 424 / 2,683 (all runtime-log ones) | 77 | 0.18 | 0.21 | 0.28 | 0.36 |
| exe | 2 / 12 | | | | | |

`metal -c` is 90-95% of the tool time in every group (ps: 1.34 s of 1.50 s wall per shader; cs 7.09 of 7.71); the
Python passes take 0.005-0.025 s per shader. Peak `metal` RSS: median 82 MB, p99 930 MB, max 5.9 GB (a 25 MB
ScreenProbes kernel), so 4 parallel jobs fit in 24 GiB even with two huge kernels at once. MSL written for the built
set: 12.8 GB (not kept; only failed builds keep a `.metal.gz`); metallibs: 12,184 files, 3.11 GB.

Measured throughput:
- 4 jobs, ps/ms/vs mix (04:49-05:36): **10,435 shaders/h**, 3.94 job-seconds per wall second (no measurable
  scaling loss at 4).
- cs-heavy, 2 jobs (12:01-13:08): 837 shaders/h.
- Whole run, all phases: 12,352 compiled in 12,917 s of active wall time = 3,443/h (job count 4, 3, 2, 1 at
  different times, while GPU tests and other workers ran; one 5.5 h stall of the earlier session's process is
  excluded).

Projection for everything (measured job seconds of built rows + unbuilt rows x their SPIR-V bytes x the stage's
measured seconds per MiB: cs 5.9, ms 3.5, ps 2.5, vs 1.9): **70,500 job-seconds = 4.9 h at 4 jobs** (ideal
scaling, which held at 4 jobs on the measured mix); main corpus alone 48,300 job-s = 3.4 h; library 22,700 job-s
= 1.6 h. The huge kernels add their own 80-530 s each (included). Device pipeline builds are separate and not
projected here (spike/s5.2 estimated about 12.6 h cold; mesh pipelines in this session took about 2 s each with other jobs running).

Not done for throughput: no change gave a measured speed-up of `metal -c` itself; ordering by size (longest first)
inside the "rest" bucket would shorten the tail at the end of a full run, not measured.

## 7. Counts per stage after each fix (main corpus, 26,503)

> Round 3 note: the last two rows' "about 1,170" and the bucket table are superseded; exact final counts are in R3.1 and the
> route table of R3.3. After round 3 the only unbuilt-by-design shaders are the 195 geometry shaders; every mesh shader
> has a pipeline route (hw / split64 / mesh_as_compute), the 28 threadgroup-memory compute shaders are fixed, fp64 and
> the huge kernels build.


Known-failing shaders per stage. Row 1 is spike/s5.2's measurement (26,296 + the 207-shader supplement, which added
1 atomics case); each later row applies one fix, with the evidence named. Stage sizes: vs 2,236, ps 12,101,
cs 2,689, ms 9,282, gs 195.

| after | vs | ps | cs | ms | gs | total | evidence |
|---|---:|---:|---:|---:|---:|---:|---|
| S0.4 recipe unchanged | 1,252 | 1,018 | 60 | 4,631 | 195 | **7,156** | spike/s5.2 |
| + `split_bindings` | 1,252 | 1,018 | 60 | 4,631 | 195 | 7,156 | no change in counts; layout now correct (557/557 reflected, section 1) |
| + MSL 3.1 | 1,252 | 0 | 40 | 4,631 | 195 | 6,118 | 0 atomics failures in 19,852 built |
| + `lower_vertex_lane` | 0 | 0 | 40 | 4,631 | 195 | 4,866 | all 1,438 vs built compile; 640 run on data (section 2) |
| + mesh step 1 (dead outputs) | 0 | 0 | 40 | 1,223 (model); measured: 2,811 rescued, 597 of the model's 3,408 not run | 195 | 1,458 | section 3 |
| + mesh step 2 (trim) | 0 | 0 | 40 | about 1,170 (36 of 85 measured rescued) | 195 | about 1,405 | section 3 |
| + `shrink_lds` | 0 | 0 | 16 | about 1,170 | 195 | about 1,381 | 24/24 pipelines |
| + `soft_f64` | 0 | 0 | 11 | about 1,170 | 195 | about 1,376 | 5/5 pipelines, library tested on GPU |
| + `noinline_hot_helpers` and no 300 s limit | 0 | 0 | **4** | about 1,170 | 195 | **about 1,369 (5.2%)** | 7/7 pipelines (section 5) |
| + round 3: meshlet split (SPIR-V) and mesh-as-compute | 0 | 0 | 4 | **0** (1,135 split64, 50 mesh_as_compute, 8,097 hw) | 195 | 199 | R3.2-R3.3 |
| + round 3: `x_buf_device` | 0 | 0 | **0** | 0 | 195 | **195** (the geometry shaders only) | R3.4 |

What remains failing, bucketed:

| bucket | count | what it needs | where |
|---|---:|---|---|
| mesh over the size limit at 128 vertices, fits at 64/64 | about 1,120 (1,051 model step 3 + about 70 step-2 measured failures) | meshlet split in the translator, or dead-output elimination at pipeline creation for the 926 unpaired; until then mesh-as-compute | `patches/mesh_outputs.md`; manifest `mesh_route=split64` |
| mesh over 124 unique scalars even after steps 1-2 | 50 | mesh-as-compute (or fp16 varyings) | manifest `mesh_route=mesh_as_compute` |
| geometry shaders | 195 | no Metal stage; no pipeline the title creates uses them in the evidence of section 4 | section 4 |
| cs: LDS allocation 32 KiB + wave64 exchange buffer | 4 | translator: exchange buffer in device memory | `patches/x_buf_device_memory.md` |

Known open items that are not failures: 3 vertex shaders that hang the vertex stage on synthetic data (section 2);
all 7 huge kernels need 6-8 minutes of cold pipeline build each; 2,236 vs / 12,101 ps paired with real vertex
inputs and formats were not built as full pipelines here (the ps pipelines used a stub vertex function).

## Not run / not done (round 2 list; round 3 changes marked)

- Round 3: the batch finished; the meshlet split, the 4 LDS cases and mesh-as-compute are implemented; the GPU comparison of the
  split has the data limit stated in R3.2; the mesh-as-compute vertex shader and the x_buf compute shaders were not run on
  data; the three-shader hang cause is established (R3.6) but real draws' loop limits are unknown; the reviewer's hung
  probe is not identified (R3.5).

- No translated shader was checked for correct output against the console, except the vertex-route comparison and
  the soft-f64 library; nothing here ran a pixel, mesh or compute shader of the corpus on data.
- The batch did not finish the corpus: 7,077 of the main 26,503 (and 2,259 library, 79 fspx/bvh, 10 exe) are
  unbuilt; `batch.py --fast-resume` continues it (projected 4.9 h at 4 jobs for all of it).
- `mesh_pso.py` was stopped during its step 1/2 pass (597 step-1 and 37 step-2 shaders not measured; split check
  done on a 200-shader sample only).
- The meshlet split itself, the 4 LDS cases and GS emulation are not implemented here (design/patch files only).
- The 612 subgroup vertex shaders that need descriptor tables were compiled but not run on data.
- x86_64: module and tests built; no x86_64 binary was run.

## Review response (round 2)

Both blocking findings of `REVIEW.md` (round 1) are fixed, each with a test that asserts the measured result. Run
2026-11-26 14:45-14:49 on the arm64 build `port/build/shaderc_msl-arm64` (load average 5.6-11, other agents active).

**1. `Catalog::load` dropped 589 shaders.** Cause confirmed: every line starting with `#` was taken as a comment;
589 manifest names start with `#` (209 ms, 338 ps, 42 vs). Fix (`src/catalog.cpp`): a line is a comment only if it
starts with `#` and contains no tab. The two header lines `batch.py` writes contain no tab; every data line has at
least 8 tabs (11 columns), and `batch.py` already skips names containing a tab or newline, so the rule is
unambiguous. No manifest or batch change was needed (keys and metallibs unchanged).

`tests/catalog_test.mm` now asserts:
- a synthetic manifest (2 header lines, rows named `#FHash_1`, `# space`, `PlainName`) loads 3 of 3 rows with the
  right fields and root;
- the loaded count equals the manifest's data lines counted independently (lines containing a tab), and every row
  resolves by name to an entry with the same key and stage, including every `#`-prefixed row;
- 2 more pipelines built from `#`-named shaders: `%VBatchTexTGCxformAc_d17d2c71` + `#FSColor2FullBevel_d17d2c71`
  (the Scaleform pixel shader the review names) and `#VBatchTexTGCxform_eca9e4f0` + `#FTexTGCxformAcMul_eca9e4f0`
  (a `#` vertex shader), with the bindings checked by reflection like the other 4.

Measured (under API + shader validation): 19,852 data lines, 19,852 loaded, 19,852 resolve; `#` names 589 of 589;
per stage cs 2,263, ms 7,156, ps 8,994, vs 1,439 rows, all resolve (cs and ps include the library/exe rows);
pairs 6/6 built, 0 reflection mismatches; test 1.9 s. Negative control: the same test compiled against the old
loader (scratch copy) fails at the synthetic step (1 of 3 rows loaded), exit 1.

**2. The two vertex tests aborted under Metal validation.** Fix: the render target in `tests/vs_lane_identity_test.mm`
and `tests/vs_lane_test.mm` is now created with `usage = MTLTextureUsageRenderTarget` (and private storage; it is
never read back). The earlier reported results were measured without validation; that was not stated before.

Assertions added: `vs_lane_identity` passes only if all 12 cases ran and passed (was: no failing case);
`vs_lane_test --expect-equal=N` (ctest passes N = 40, the `vs_lane_gen.py --limit 40` input) passes only if N shaders
ran, N are lane == kernel, and there are 0 GPU errors, 0 compile/pipeline failures, 0 differing and 0 unexplained.
Both tests print whether validation was on. `CMakeLists.txt` sets `MTL_DEBUG_LAYER=1;MTL_SHADER_VALIDATION=1` on all
four ctest tests (soft_f64, vs_lane, vs_lane_identity, catalog). The full 640-shader run (`tools/vs_lane_run.py`)
does not pass `--expect-equal` and behaves as before.

| test (ctest, validation on) | result | wall | peak RSS |
|---|---|---:|---:|
| `shaderc_msl_vs_lane_identity` | 12 of 12 cases pass | 0.34 s | |
| `shaderc_msl_vs_lane` | 40 of 40 lane == kernel, 0 GPU errors, 0 compile failures (1 differs only in the unwritten clip/cull copies, masked as before) | 186 s | 3.43 GB |
| `shaderc_msl_soft_f64` | 4,194,304 cases, 0 mismatches | 0.31 s | |
| `shaderc_msl_catalog` | as above | 1.9 s | |

Without validation the same `vs_lane` run takes 47 s wall, 1.86 GB peak RSS, same 40/40 result; shader validation
multiplies its GPU time about 5x (lane 454 vs 86 ms over the large draws), so the validated GPU timings are not
performance numbers; the performance figures in section 2 are from unvalidated runs. Not rerun under validation:
the full 640-shader `vs_lane_run.py` comparison (and therefore the 3 hanging shaders).

Builds: arm64 and x86_64 trees rebuilt clean (x86_64 Mach-O confirmed; no x86_64 binary run). Logs:
`port/build/shaderc_msl-ctest-r2-catalog-identity.log`, `port/build/shaderc_msl-ctest-r2-vs_lane-soft_f64.log`,
`port/build/shaderc_msl-vs_lane-novalidation-r2.log`.

The non-blocking points of round 1 (weaker-than-stated claims 1-11) were not reworked in this round; their wording in
the sections above is unchanged.
