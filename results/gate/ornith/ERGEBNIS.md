# CUDA fused attention gate

- date: 2026-12-04 15:00
- GPU: NVIDIA GeForce RTX 3090, 621.40
- helper: build\bin\strata-vision.exe
- baseline: build-v0.2.25\bin\strata-vision.exe
- mmproj: models\ornith\mmproj-Ornith-1.5-35B-BF16.gguf
- raw results: build\gate-final\lauf-ornith-20261204-150012

## Encode time and memory

Encode: reader's time per picture (read, prepare, encode, write), median of 3 after one discarded run. PROF: the same with STRATA_VIT_PROF=1 (synchronised stages). VRAM: nvidia-smi peak minus the reading before the reader started (0.25 s samples).

| case | tokens | patches | path | encode ms | runs ms | vs fa0 | encode ms PROF | attention ms PROF | longest FA launch ms | VRAM peak +MiB | reader MiB |
|---|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|
| 1024 | 1024 | 4096 | base | 269 | 269 / 269 / 271 | 1.00 | 284 | 171.6 | - | 1281 | - |
| 1024 | 1024 | 4096 | fa0 | 270 | 269 / 270 / 270 | 1.00 | 301 | 186.9 | - | 1281 | - |
| 1024 | 1024 | 4096 | fa1 | 147 | 147 / 149 / 147 | 1.84 | 148 | 37.1 | - | 1261 | - |
| 1080p | 2040 | 8160 | base | 1047 | 1047 / 1047 / 1049 | 1.00 | 1161 | 936.4 | - | 1341 | - |
| 1080p | 2040 | 8160 | fa0 | 1048 | 1049 / 1048 / 1046 | 1.00 | 1100 | 873.6 | - | 1341 | - |
| 1080p | 2040 | 8160 | fa1 | 357 | 357 / 357 / 361 | 2.94 | 359 | 135.6 | - | 1321 | - |
| 4096 | 4096 | 16384 | base | 4237 | 4234 / 4237 / 4237 | 1.00 | 4349 | 3889.0 | - | 1483 | - |
| 4096 | 4096 | 16384 | fa0 | 4237 | 4237 / 4237 / 4243 | 1.00 | 4358 | 3894.3 | - | 1483 | - |
| 4096 | 4096 | 16384 | fa1 | 982 | 982 / 981 / 982 | 4.31 | 985 | 523.5 | - | 1447 | - |
| 8192 | 8192 | 32768 | base | 11058 | 11057 / 11062 / 11058 | 1.00 | 11083 | 10157.6 | - | 2727 | - |
| 8192 | 8192 | 32768 | fa0 | 11060 | 11060 / 11057 / 11063 | 1.00 | 11086 | 10158.8 | - | 2727 | - |
| 8192 | 8192 | 32768 | fa1 | 3003 | 3003 / 3000 / 3004 | 3.68 | 3007 | 2083.9 | - | 1699 | - |
| 16384 | 16384 | 65536 | base | 42361 | 42361 / 42360 / 42371 | 1.00 | 42432 | 40591.8 | - | 3231 | - |
| 16384 | 16384 | 65536 | fa0 | 42368 | 42368 / 42368 / 42365 | 1.00 | 42463 | 40619.7 | - | 3231 | - |
| 16384 | 16384 | 65536 | fa1 | 10261 | 10261 / 10268 / 10256 | 4.13 | 10263 | 8423.0 | - | 2203 | - |

## Accuracy (SVE files, per-token cosine)

Gate: mean per-token cosine of fa1 against fa0 >= 0.9999 for every case.

| case | A | B | tokmean | tokmin | maxabs | rel_rms | gate |
|---|---|---|---:|---:|---:|---:|---|
| 1024 | fa0 | fa1 | 0.999407000 | 0.459460000 | 0.4614 | 0.04612 | FAIL |
| 1024 | base | fa0 | 1.000000000 | 1.000000000 | 0 | 0 |  |
| 1024 | base | fa1 | 0.999407000 | 0.459460000 | 0.4614 | 0.04612 |  |
| 1080p | fa0 | fa1 | 0.999998000 | 0.999665000 | 0.03827 | 0.002954 | PASS |
| 1080p | base | fa0 | 1.000000000 | 1.000000000 | 0 | 0 |  |
| 1080p | base | fa1 | 0.999998000 | 0.999665000 | 0.03827 | 0.002954 |  |
| 4096 | fa0 | fa1 | 0.999997000 | 0.999431000 | 0.03662 | 0.003114 | PASS |
| 4096 | base | fa0 | 1.000000000 | 1.000000000 | 0 | 0 |  |
| 4096 | base | fa1 | 0.999997000 | 0.999431000 | 0.03662 | 0.003114 |  |
| 8192 | fa0 | fa1 | 0.999994000 | 0.993330000 | 0.1167 | 0.005254 | PASS |
| 8192 | base | fa0 | 1.000000000 | 1.000000000 | 0 | 0 |  |
| 8192 | base | fa1 | 0.999994000 | 0.993330000 | 0.1167 | 0.005254 |  |
| 16384 | fa0 | fa1 | 0.999994000 | 0.996151000 | 0.09617 | 0.004212 | PASS |
| 16384 | base | fa0 | 1.000000000 | 1.000000000 | 0 | 0 |  |
| 16384 | base | fa1 | 0.999994000 | 0.996151000 | 0.09617 | 0.004212 |  |

## Default path byte-identical (SHA-256 of the SVE files, base against fa0)

Each file is the output of the last timed run of that path.

| case | run | base SHA-256 | fa0 SHA-256 | identical |
|---|---|---|---|---|
| 1024 | encode | d3740c1d72085610fbb9059a1572df51909703f86e9fddbf7141d8b6796d82ba | d3740c1d72085610fbb9059a1572df51909703f86e9fddbf7141d8b6796d82ba | yes |
| 1024 | PROF | d3740c1d72085610fbb9059a1572df51909703f86e9fddbf7141d8b6796d82ba | d3740c1d72085610fbb9059a1572df51909703f86e9fddbf7141d8b6796d82ba | yes |
| 1080p | encode | 2950d05a82606e44a852d960ea555d7af16628f31ba70b95c09988ad38c0bee7 | 2950d05a82606e44a852d960ea555d7af16628f31ba70b95c09988ad38c0bee7 | yes |
| 1080p | PROF | 2950d05a82606e44a852d960ea555d7af16628f31ba70b95c09988ad38c0bee7 | 2950d05a82606e44a852d960ea555d7af16628f31ba70b95c09988ad38c0bee7 | yes |
| 4096 | encode | 6535d403f79b25558fc32b3999efe0be77fbb954094d149bcf2fb00ca7c3de89 | 6535d403f79b25558fc32b3999efe0be77fbb954094d149bcf2fb00ca7c3de89 | yes |
| 4096 | PROF | 6535d403f79b25558fc32b3999efe0be77fbb954094d149bcf2fb00ca7c3de89 | 6535d403f79b25558fc32b3999efe0be77fbb954094d149bcf2fb00ca7c3de89 | yes |
| 8192 | encode | ee5a3309e58129a75b8dc961fa5319318e5f0200f9b6c0431d1ed67ca6d15b38 | ee5a3309e58129a75b8dc961fa5319318e5f0200f9b6c0431d1ed67ca6d15b38 | yes |
| 8192 | PROF | ee5a3309e58129a75b8dc961fa5319318e5f0200f9b6c0431d1ed67ca6d15b38 | ee5a3309e58129a75b8dc961fa5319318e5f0200f9b6c0431d1ed67ca6d15b38 | yes |
| 16384 | encode | 431a7e5194fd1a49d6bbd3f1050e4b6009f847f1436fd92cbebac409cda80f0f | 431a7e5194fd1a49d6bbd3f1050e4b6009f847f1436fd92cbebac409cda80f0f | yes |
| 16384 | PROF | 431a7e5194fd1a49d6bbd3f1050e4b6009f847f1436fd92cbebac409cda80f0f | 431a7e5194fd1a49d6bbd3f1050e4b6009f847f1436fd92cbebac409cda80f0f | yes |

## Synthetic kernel test (strata-vision-own-attn-test)

exit 0 (0 PASS, 77 SKIP = FA not available, else FAIL)

```
CUDA attention: min row cosine 0.999999974, relative rms error 0.00017: PASS
```

Revision: f60ce7a95 vision: CUDA attention launches whole waves of blocks
Build: build
Reader: build\bin\strata-vision.exe
Baseline: build-v0.2.25\bin\strata-vision.exe with STRATA_VIT_FA=0
Bench exit: 1
