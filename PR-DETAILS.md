## Problem and result

The CUDA picture reader (`terminal/tools/vision/own`) computes each layer's attention as chunked cuBLAS products: S = K Q^T
into a score buffer, a softmax kernel, then O = V P. On large pictures this is most of the encode: at 4,096 tokens,
`STRATA_VIT_PROF=1` puts 3,897 of 4,358 ms into the attention (summed over all 27 layers). From 8,192 tokens on, the score
buffer is about 1 GB of the reader's VRAM peak. The HIP reader has a fused kernel for gfx11 (`k_attn_fa_gfx11`,
`STRATA_VIT_FA`); CUDA had none.

With `STRATA_VIT_FA` set to a non-zero number, on a card with compute capability 8.0 or newer and a build with code for it,
the CUDA reader computes the attention in one kernel and allocates no score buffer. Unset or `0`, it runs as before: its
output files are byte-identical to the reader built from `781d7d55a` (v0.2.25, the latest release).

RTX 3090 (sm_86, 82 SMs), Windows 11, synthetic screenshots with 16 px text. Reader time per picture (read, prepare, encode,
write): three runs after one discarded run, and their median. VRAM: nvidia-smi peak minus the reading before the reader
started, sampled every 0.25 s, weights included. The 1920 x 1080 picture is resized to 1920 x 1088 (8,160 patches).

Qwen4-35B-A3B, `mmproj-F16.gguf` from the Hugging Face repo `unsloth/Qwen4-35B-A3B-GGUF` (SHA-256 `3805de49141d...`):

| picture (px) | tokens | patches | `=0` runs ms | `=0` median | `=1` runs ms | `=1` median | speed-up | VRAM peak `=0` / `=1` MiB |
|---|---:|---:|---|---:|---|---:|---:|---:|
| 1024 x 1024 | 1,024 | 4,096 | 267 / 269 / 268 | 268 | 156 / 145 / 147 | 147 | 1.82x | 1,281 / 1,261 |
| 1920 x 1080 | 2,040 | 8,160 | 1,038 / 1,041 / 1,040 | 1,040 | 355 / 355 / 358 | 355 | 2.93x | 1,341 / 1,321 |
| 2048 x 2048 | 4,096 | 16,384 | 4,250 / 4,255 / 4,252 | 4,252 | 980 / 982 / 983 | 982 | 4.33x | 1,483 / 1,447 |
| 4096 x 2048 | 8,192 | 32,768 | 11,064 / 11,064 / 11,065 | 11,064 | 3,001 / 3,000 / 3,001 | 3,001 | 3.69x | 2,727 / 1,699 |
| 4096 x 4096 | 16,384 | 65,536 | 42,371 / 42,360 / 42,365 | 42,365 | 10,264 / 10,264 / 10,258 | 10,264 | 4.13x | 3,231 / 2,203 |

Ornith-1.5-35B, `mmproj-Ornith-1.5-35B-BF16.gguf` from `ornith-ai/Ornith-1.5-35B-A3B-GGUF` (SHA-256 `1921a36a85ae...`),
same pictures:

| picture (px) | tokens | patches | `=0` runs ms | `=0` median | `=1` runs ms | `=1` median | speed-up | VRAM peak `=0` / `=1` MiB |
|---|---:|---:|---|---:|---|---:|---:|---:|
| 1024 x 1024 | 1,024 | 4,096 | 269 / 270 / 270 | 270 | 147 / 149 / 147 | 147 | 1.84x | 1,281 / 1,261 |
| 1920 x 1080 | 2,040 | 8,160 | 1,049 / 1,048 / 1,046 | 1,048 | 357 / 357 / 361 | 357 | 2.94x | 1,341 / 1,321 |
| 2048 x 2048 | 4,096 | 16,384 | 4,237 / 4,237 / 4,243 | 4,237 | 982 / 981 / 982 | 982 | 4.31x | 1,483 / 1,447 |
| 4096 x 2048 | 8,192 | 32,768 | 11,060 / 11,057 / 11,063 | 11,060 | 3,003 / 3,000 / 3,004 | 3,003 | 3.68x | 2,727 / 1,699 |
| 4096 x 4096 | 16,384 | 65,536 | 42,368 / 42,368 / 42,365 | 42,368 | 10,261 / 10,268 / 10,256 | 10,261 | 4.13x | 3,231 / 2,203 |

Accuracy. The fused kernel keeps the attention scores in F32 where the cuBLAS path writes them as F16 before the softmax,
so `=1` is not bit for bit the same as `=0`; on average it is closer to the exact attention:

- The kernel alone (this revision's `vit_attn_cuda.cuh`), on q, k and v dumped from the reader's cuBLAS path by a local
  build (layers 0, 13 and 26 of ten generated pictures, 36 to 32,640 patches, both towers), against the exact attention of
  the same F16 inputs in double precision: relative RMS error 1.2e-5 to 7.6e-5, 4x to 23x below the cuBLAS path's (0.8e-4
  to 6.8e-4) on every dumped layer, the worst head row 5x to 41x below.
- The whole encoder against the reader's CPU path, on 28 generated pictures per mmproj (UI, code, tables, small text, a
  chart, gradients, noise, flat colours, stripes, checkerboards, a JPEG at quality 15, sizes from 64 x 64 to 3840 x 2160):

  | mmproj | path | relative RMS error, mean / worst picture | mean token cosine, worst picture | min token cosine, mean / worst picture |
  |---|---|---:|---:|---:|
  | Qwen4 | `=0` | 0.00409 / 0.01510 | 0.999910 | 0.997308 / 0.985232 |
  | Qwen4 | `=1` | 0.00285 / 0.00705 | 0.999984 | 0.999029 / 0.993684 |
  | Ornith | `=0` | 0.00507 / 0.01289 | 0.999922 | 0.994944 / 0.951217 |
  | Ornith | `=1` | 0.00347 / 0.00839 | 0.999982 | 0.995393 / 0.921348 |

  `=1` has the lower relative RMS error on 24 of 28 Qwen4 and 25 of 28 Ornith pictures, and the same or a higher mean
  token cosine on all but one of the 56. Its worst token is lower than with `=0` on 10 (Qwen4) and 11 (Ornith) of the 28 pictures,
  by at most 0.002 with one exception: on the Ornith 3840 x 2160 picture at 8,160 tokens (limit 8,192) one token drops to
  0.921 with `=1` against 0.997 with `=0` (mean token cosine 0.999984 against 0.999990, relative RMS error 0.00469 against
  0.00473).

  The CPU path is not an exact reference either. Against a local diagnostic build of the encoder with exact attention (not
  part of this PR), the worst token of that picture is 0.9987 with `=1` and 0.890 with `=0` (the CPU path: 0.901). Against
  that build, the largest drop of `=1` below `=0` is on the Ornith 3840 x 2160 picture at 4,080 tokens (limit 4,096): 0.982
  against 0.997.

`=1` against `=0` on the timing pictures above: cosine per image token (2,048 wide), mean and minimum over the picture, and
the largest absolute difference of one value.

| tokens | Qwen4 mean | Qwen4 min | Qwen4 max abs | Ornith mean | Ornith min | Ornith max abs |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 0.999995 | 0.997130 | 0.0364 | 0.999407 | 0.459460 | 0.4614 |
| 2,040 | 0.999998 | 0.999448 | 0.0127 | 0.999998 | 0.999665 | 0.0383 |
| 4,096 | 0.999998 | 0.999724 | 0.0167 | 0.999997 | 0.999431 | 0.0366 |
| 8,192 | 0.999997 | 0.993688 | 0.0999 | 0.999994 | 0.993330 | 0.1167 |
| 16,384 | 0.999993 | 0.974672 | 0.1438 | 0.999994 | 0.996151 | 0.0962 |

On the Ornith 1,024-token picture the mean is 0.999407, below my gate of 0.9999, and one token drops to 0.459. To see which
path is off, both were compared with the reader's CPU path on the same pictures (not run at 16,384 tokens):

| tokens | mmproj | CPU vs `=0` mean / min | CPU vs `=0` rel. RMS | CPU vs `=1` mean / min | CPU vs `=1` rel. RMS |
|---:|---|---:|---:|---:|---:|
| 1,024 | Qwen4 | 0.999996 / 0.997839 | 0.0039 | 0.999999 / 0.999945 | 0.0015 |
| 1,024 | Ornith | 0.999409 / 0.460082 | 0.0460 | 0.999999 / 0.999732 | 0.0024 |
| 2,040 | Qwen4 | 0.999998 / 0.999622 | 0.0019 | 0.999999 / 0.999229 | 0.0022 |
| 2,040 | Ornith | 0.999998 / 0.999763 | 0.0029 | 0.999999 / 0.999819 | 0.0019 |
| 4,096 | Qwen4 | 0.999997 / 0.997371 | 0.0031 | 0.999999 / 0.997744 | 0.0024 |
| 4,096 | Ornith | 0.999997 / 0.998373 | 0.0031 | 0.999999 / 0.998568 | 0.0019 |
| 8,192 | Qwen4 | 0.999998 / 0.997455 | 0.0030 | 0.999999 / 0.999009 | 0.0019 |
| 8,192 | Ornith | 0.999996 / 0.999001 | 0.0035 | 0.999997 / 0.994104 | 0.0040 |

On the Ornith 1,024-token picture the cuBLAS path is the outlier: its worst token is 0.460 against the CPU, the fused
path's 0.9997. The fused path is worse than the cuBLAS path against the CPU on two of these eight: Qwen4 at 2,040 tokens
(min 0.99923 against 0.99962, relative RMS error 0.0022 against 0.0019) and Ornith at 8,192 tokens (min 0.9941 against
0.9990, relative RMS error 0.0040 against 0.0035).

## Related discussion

#7898 asks whether an opt-in kernel fits the own reader and whether it could become the default on sm80+ later. I opened
this draft together with it so the code can be read alongside. The picture cache from the same work follows as a separate
PR and will be linked here.

## Approach

- `vit_attn_cuda.cuh`: one block holds 128 queries of one head, eight warps of 16 queries that share each key and value
  tile, and walks the keys in shared memory tiles of 64. K and V each get their own tile, laid out the same way (one row
  per key). Both products run on `mma.sync` with F16 inputs and F32 accumulation. Q K^T uses `m16n8k16` with the key
  fragments read by `ldmatrix`, and for a head size that is an odd multiple of 8 one `m16n8k8` step takes the last 8
  dimensions, so 72 runs as 72, not padded to 80. The scores stay in F32: an online softmax keeps maximum, sum and output
  in F32 (exponentials on `ex2.approx.ftz`, with log2(e) folded into one FFMA). The unnormalised probabilities, relative to
  the running maximum, are rounded to F16 for the second product, and the output is divided by the sum at the end. P never
  leaves registers (the C fragments of two score blocks of 8 keys are the A fragment of 16 keys), and `ldmatrix.trans`
  reads the V tile as the B fragments, so there is no transposed copy of V. P V of each key tile goes into fresh
  accumulators that are added to the output in F32 together with the softmax rescaling. This follows an observation, not an
  established cause: the first version of this kernel, which summed P V over all keys in one accumulator and rounded the
  scores to F16, came out systematically smaller than the exact attention in the kernel-only check (by up to 2e-4 relative
  at 32,640 patches, as does the cuBLAS path); this version stays within 1.4e-6. The structure follows the existing gfx11
  kernel. Launch bounds ask for 2 blocks per SM (at most 128 registers), 22 KB of shared memory a block at head size 72.
  With CUDA 13.5 for sm_86, `attention<72>` uses all 128 registers and an 8-byte stack frame (ptxas: 8 bytes of spill
  stores, 12 bytes of spill loads).
- Where the time goes: the cuBLAS path runs on the tensor cores too. The fused kernel saves writing the scores to VRAM and
  reading them back for the softmax and for P V, and the launches in between. With `STRATA_VIT_PROF=1` the attention at
  4,096 tokens took 525 ms with `=1` against 3,897 ms with `=0` (Qwen4, all 27 layers).
- Selection (`VitGpu::load`): any non-zero `STRATA_VIT_FA` asks for it. The kernel is used when `cudaFuncGetAttributes`
  succeeds and reports PTX for sm80 or newer, so a binary built only for older targets (whose kernel body is empty) falls
  back even on a new card, and when the head size is a multiple of 8 (`VitGpu::encode` takes no head size above 96 in
  any case). Otherwise the reader prints one line and keeps cuBLAS.
- Launches: the blocks of one attention are numbered head by head on a one-dimensional grid. The existing `fa_units` cap
  (2^29 query x key x head units per launch) stays, and a launch takes the larger of the cap and four waves of the card,
  rounded down to whole waves. A wave is multiprocessors times resident blocks per SM, from the occupancy calculator: 82 x 2
  = 164 blocks on the RTX 3090. From 2,040 tokens on the floor wins, and a launch is 656 blocks: a 16,384-token picture
  (8,192 blocks a layer) runs 13 launches per layer, where the cap alone would give 128 launches of 64 blocks, under half a
  wave. This revision does not measure the longest launch on CUDA; at 16,384 tokens the profiled attention time (8.43 s)
  divided by its 351 launches is 24 ms on average, against the Windows display timeout of 2 s.
- Compatibility: with `STRATA_VIT_FA` unset or `0`, the selection, the buffer sizing and the attention loop take their
  previous paths. HIP behaves as before; three changes reach the HIP build: the FA members moved out of the HIP-only `#if`
  (same declarations, new order), the new `fa_wave` field, and an `sp_elems &&` condition in the buffer sizing that is
  always true there. SYCL, Metal and the CPU reader are not touched.
- With the switch on, the result is not bit for bit the cuBLAS path's: the scores stay in F32 (the cuBLAS path writes them
  as F16), P is rounded to F16 before it is normalised (the cuBLAS path rounds the normalised probabilities), and the sums
  run in another order.
- `strata-vision-own-attn-test` (CUDA builds, not built by default) checks the kernel on synthetic data against the exact
  attention in double precision on the CPU: head size 72, two heads, 200 keys, so the last key tile and the second query
  tile of each head are partial. Two launches of three blocks and one split the second head's blocks, and the 64 rows past
  the last query must stay untouched. It passes with a row cosine of at least 0.9999 and a relative RMS error below 0.005,
  and exits 77 (skip) without an sm80+ card or code.
- `docs/DETAILS.md` (Images, vision settings): how to turn it on, what it needs, what happens where it cannot run.

## Validation

Six commits on `781d7d55a` (v0.2.25): the code ends at `f60ce7a95`, the last commit `f1e7d5954` only corrects `docs/DETAILS.md`. Windows 11 (10.0.26300), CUDA 13.5 (V13.5.37), MSVC 19.44
(VS 2022 Build Tools), CMake 4.4.4, Ninja, RTX 3090 (driver 621.40). Synthetic and generated pictures only. The timing,
accuracy and test runs above and below use the reader built from `f60ce7a95`, the baseline is the reader built from
`781d7d55a`. Two checks use local diagnostic builds that are not part of this PR: the dump of q, k and v for the
kernel-only check (the check itself runs this revision's kernel) and the encoder with exact attention.

**Passed:**

- CUDA build for sm_86, this revision:
  `cmake -S terminal/tools/vision -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_PORTABLE=OFF -DSTRATA_VISION_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_CXX_STANDARD=17`
  then `cmake --build build --target strata-vision strata-vision-own-attn-test strata-vision-own-test strata-vision-own-cpu-test strata-vision-own-compare strata-vision-own-prep-check strata-vision-own-resize-vectors`
- CUDA build for the architectures of the cuda13 package (portable), this revision:
  `-DSTRATA_PORTABLE=ON "-DCMAKE_CUDA_ARCHITECTURES=75-real;86-real;89-real;120-real;120-virtual"`, targets `strata-vision
  strata-vision-own-attn-test`. The sm_75 code compiles with an empty kernel body (`cuobjdump -res-usage`: 4 registers,
  no shared memory for every `attention<HD>`). No warnings from the changed files (the only ones, C4244 in the standard
  library, come from the untouched `gguf_lite.cpp`).
- CPU tests, this revision, no GPU: `build/own/strata-vision-own-test` (ok; with the Qwen4 `mmproj-F16.gguf` as argument
  also ok: 27 layers, width 1152, 16 heads of 72), `strata-vision-own-cpu-test` (all passed), `strata-vision-own-prep-check`
  (self-checks ok), `strata-vision-own-resize-vectors engine/tests/data/clean_p2/image-vectors` (17 picture cases,
  0 failures).
- `build/own/strata-vision-own-attn-test` on the RTX 3090: `CUDA attention: min row cosine 0.999999974, relative rms
  error 0.00017: PASS`.
- Default path unchanged: the reader built from `781d7d55a` (v0.2.25) against this one with `STRATA_VIT_FA=0`, five
  pictures and two mmproj: per-token cosine 1.0 and max abs difference 0, the output files SHA-256-identical in all 10
  cases (also with `STRATA_VIT_PROF=1`), times within 0.5%.
- My accuracy gate (mean per-token cosine of `=1` against `=0` at least 0.9999) on 9 of the 10 pictures.
- The timing and accuracy tables above.

**Reproducing the tables** (scripts and raw results in [leminkozey/Strata@cuda-vit-fa-results](https://github.com/leminkozey/Strata/tree/cuda-vit-fa-results), local paths replaced: `build` is this revision's
build folder, `build-v0.2.25` the release's, `models\qwen4` and `models\ornith` hold the mmproj files):

- Timing, gate and default path, once per mmproj: `python bench_cuda_fa.py --generate-only --images pictures --out run`,
  then `python bench_cuda_fa.py --helper build/bin/strata-vision.exe --baseline-helper build-v0.2.25/bin/strata-vision.exe
  --compare build/own/strata-vision-own-compare.exe --mmproj <mmproj> --images pictures --out run --markdown run/ERGEBNIS.md
  --cases 1024 1080p 4096 8192 16384` (`results/gate/<mmproj>/`).
- CPU table: the same pictures through the reader's CPU path (`build/bin/strata-vision.exe --mmproj <mmproj> --max-tokens
  <tokens rounded up to 1,024>` without `--gpu`, one `ENC <picture> <cpu.sve>` line per picture, 16,384 tokens not run),
  then `build/own/strata-vision-own-compare.exe <cpu.sve> run/<case>-fa0.sve` and the same with `-fa1.sve`
  (`results/gate/cpu-vs-gpu.txt`).
- 28 generated pictures: `python gen_korpus.py build/korpus/bilder`, then `python genauigkeit.py
  build/bin/strata-vision.exe build/own/strata-vision-own-compare.exe v2-f60ce7a` (CPU references, `=0` and `=1` through
  `korpus_run.py`; `results/korpus/GENAUIGKEIT.md`).
- Kernel alone: `nvcc -O2 -std=c++17 -arch=sm_86 attn_harness.cu -o attn_harness.exe` (`final.cuh` is this revision's
  `vit_attn_cuda.cuh`), then `python dump.py qwen4/winzig-64 qwen4/schach-32 qwen4/code-dunkel qwen4/fliesstext-klein
  qwen4/desktop-4k-b8192 ornith/einfarbig-grau ornith/punkt-auf-weiss ornith/tabelle ornith/desktop-1080p
  ornith/desktop-4k-b4096` on the layers the local dump build wrote (`results/kernel/harness-f60ce7a95.txt`).
- Exact attention: `python orakel_vergleich.py`, `strata-vision-own-compare` of `=0`, `=1` and the CPU path against the
  diagnostic build's output (`results/korpus/oracle-comparison.txt`).

**Failed:**

- My accuracy gate on the Ornith 1,024-token picture: mean 0.999407, min 0.459. Against the CPU path the fused result is
  the close one there and the cuBLAS result the outlier (see above): on that picture the gate measures the cuBLAS path's
  error.

**Not run:**

- HIP build: no ROCm here, which is why this is a draft. Could someone with ROCm build `strata-vision` with HIP on this
  branch? `vit_gpu.cu` is shared with HIP, and the three changes listed under Compatibility are compiled there too but were
  not built.
- Other NVIDIA GPUs: only an RTX 3090 (sm_86) ran it. The kernel needs sm80 or newer. The published packages carry code for
  sm_75/86/89/120 plus compute_120 PTX (cuda13), sm_60/61/70/75/80/86/89/120 plus compute_89 PTX (cuda12) and sm_121 (DGX
  Spark), so the kernel would be selected on RTX 30/40/50, A100, the DGX Spark and, through PTX, H100; only sm_86 ran. Cards
  that get sm_60 to sm_75 code keep cuBLAS. The four-wave floor and the 128-query block were tuned on the 3090 only.
- CUDA 12.9 build for the cuda12 package's architectures.
- Linux build and run.
- `compute-sanitizer` memcheck and racecheck: not installed here.
- Real photos and screenshots: only the generated pictures above.

## Limits

- Opt-in only. Turning it on by default would need results from more cards and agreement in #7898.
- Compute capability 8.0 and newer and a head size that is a multiple of 8 (the Qwen towers have 72); elsewhere cuBLAS as
  before.
- Not bit-identical to the cuBLAS path; see the accuracy section, including the Ornith 3840 x 2160 picture at 8,160 tokens
  (limit 8,192).
- `STRATA_VIT_FA_UNITS` and the longest-launch line of `STRATA_VIT_PROF` stay HIP-only. On CUDA the attention time comes
  from the existing profile line, which sums over all layers.
