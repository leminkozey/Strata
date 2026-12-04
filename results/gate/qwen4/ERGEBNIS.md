# CUDA fused attention gate

- date: 2026-12-04 14:40
- GPU: NVIDIA GeForce RTX 3090, 621.40
- helper: build\bin\strata-vision.exe
- baseline: build-v0.2.25\bin\strata-vision.exe
- mmproj: models\qwen4\mmproj-F16.gguf
- raw results: build\gate-final\lauf-qwen4-20261204-144052

## Encode time and memory

Encode: reader's time per picture (read, prepare, encode, write), median of 3 after one discarded run. PROF: the same with STRATA_VIT_PROF=1 (synchronised stages). VRAM: nvidia-smi peak minus the reading before the reader started (0.25 s samples).

| case | tokens | patches | path | encode ms | runs ms | vs fa0 | encode ms PROF | attention ms PROF | longest FA launch ms | VRAM peak +MiB | reader MiB |
|---|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|
| 1024 | 1024 | 4096 | base | 267 | 267 / 267 / 267 | 1.00 | 300 | 185.8 | - | 1281 | - |
| 1024 | 1024 | 4096 | fa0 | 268 | 267 / 269 / 268 | 1.00 | 283 | 170.6 | - | 1281 | - |
| 1024 | 1024 | 4096 | fa1 | 147 | 156 / 145 / 147 | 1.82 | 148 | 36.5 | - | 1261 | - |
| 1080p | 2040 | 8160 | base | 1037 | 1037 / 1036 / 1038 | 1.00 | 1153 | 928.3 | - | 1341 | - |
| 1080p | 2040 | 8160 | fa0 | 1040 | 1038 / 1041 / 1040 | 1.00 | 1093 | 865.9 | - | 1341 | - |
| 1080p | 2040 | 8160 | fa1 | 355 | 355 / 355 / 358 | 2.93 | 359 | 136.1 | - | 1321 | - |
| 4096 | 4096 | 16384 | base | 4234 | 4232 / 4237 / 4234 | 1.00 | 4382 | 3923.7 | - | 1483 | - |
| 4096 | 4096 | 16384 | fa0 | 4252 | 4250 / 4255 / 4252 | 1.00 | 4358 | 3896.9 | - | 1483 | - |
| 4096 | 4096 | 16384 | fa1 | 982 | 980 / 982 / 983 | 4.33 | 985 | 525.4 | - | 1447 | - |
| 8192 | 8192 | 32768 | base | 11054 | 11057 / 11054 / 11047 | 1.00 | 11076 | 10155.4 | - | 2727 | - |
| 8192 | 8192 | 32768 | fa0 | 11064 | 11064 / 11064 / 11065 | 1.00 | 11078 | 10153.5 | - | 2727 | - |
| 8192 | 8192 | 32768 | fa1 | 3001 | 3001 / 3000 / 3001 | 3.69 | 3005 | 2082.8 | - | 1699 | - |
| 16384 | 16384 | 65536 | base | 42368 | 42368 / 42352 / 42376 | 1.00 | 42701 | 40786.4 | - | 3231 | - |
| 16384 | 16384 | 65536 | fa0 | 42365 | 42371 / 42360 / 42365 | 1.00 | 42460 | 40619.8 | - | 3231 | - |
| 16384 | 16384 | 65536 | fa1 | 10264 | 10264 / 10264 / 10258 | 4.13 | 10262 | 8428.9 | - | 2203 | - |

## Accuracy (SVE files, per-token cosine)

Gate: mean per-token cosine of fa1 against fa0 >= 0.9999 for every case.

| case | A | B | tokmean | tokmin | maxabs | rel_rms | gate |
|---|---|---|---:|---:|---:|---:|---|
| 1024 | fa0 | fa1 | 0.999995000 | 0.997130000 | 0.03644 | 0.004205 | PASS |
| 1024 | base | fa0 | 1.000000000 | 1.000000000 | 0 | 0 |  |
| 1024 | base | fa1 | 0.999995000 | 0.997130000 | 0.03644 | 0.004205 |  |
| 1080p | fa0 | fa1 | 0.999998000 | 0.999448000 | 0.01273 | 0.002442 | PASS |
| 1080p | base | fa0 | 1.000000000 | 1.000000000 | 0 | 0 |  |
| 1080p | base | fa1 | 0.999998000 | 0.999448000 | 0.01273 | 0.002442 |  |
| 4096 | fa0 | fa1 | 0.999998000 | 0.999724000 | 0.01665 | 0.002083 | PASS |
| 4096 | base | fa0 | 1.000000000 | 1.000000000 | 0 | 0 |  |
| 4096 | base | fa1 | 0.999998000 | 0.999724000 | 0.01665 | 0.002083 |  |
| 8192 | fa0 | fa1 | 0.999997000 | 0.993688000 | 0.09991 | 0.003791 | PASS |
| 8192 | base | fa0 | 1.000000000 | 1.000000000 | 0 | 0 |  |
| 8192 | base | fa1 | 0.999997000 | 0.993688000 | 0.09991 | 0.003791 |  |
| 16384 | fa0 | fa1 | 0.999993000 | 0.974672000 | 0.1438 | 0.004909 | PASS |
| 16384 | base | fa0 | 1.000000000 | 1.000000000 | 0 | 0 |  |
| 16384 | base | fa1 | 0.999993000 | 0.974672000 | 0.1438 | 0.004909 |  |

## Default path byte-identical (SHA-256 of the SVE files, base against fa0)

Each file is the output of the last timed run of that path.

| case | run | base SHA-256 | fa0 SHA-256 | identical |
|---|---|---|---|---|
| 1024 | encode | f1b474e500a194ff9e340aaff8ec15b5e80a96c3ecb6c5862d30a3d2f0224147 | f1b474e500a194ff9e340aaff8ec15b5e80a96c3ecb6c5862d30a3d2f0224147 | yes |
| 1024 | PROF | f1b474e500a194ff9e340aaff8ec15b5e80a96c3ecb6c5862d30a3d2f0224147 | f1b474e500a194ff9e340aaff8ec15b5e80a96c3ecb6c5862d30a3d2f0224147 | yes |
| 1080p | encode | 7358e7340e744d98b78398a9ad8a9b42de6aecd48d8473999e324e4429c21fac | 7358e7340e744d98b78398a9ad8a9b42de6aecd48d8473999e324e4429c21fac | yes |
| 1080p | PROF | 7358e7340e744d98b78398a9ad8a9b42de6aecd48d8473999e324e4429c21fac | 7358e7340e744d98b78398a9ad8a9b42de6aecd48d8473999e324e4429c21fac | yes |
| 4096 | encode | b323dd024b2bcf0e948cede8c188ff426869f0c0008d8a8da325ec8c6d042e7d | b323dd024b2bcf0e948cede8c188ff426869f0c0008d8a8da325ec8c6d042e7d | yes |
| 4096 | PROF | b323dd024b2bcf0e948cede8c188ff426869f0c0008d8a8da325ec8c6d042e7d | b323dd024b2bcf0e948cede8c188ff426869f0c0008d8a8da325ec8c6d042e7d | yes |
| 8192 | encode | b8afb220f97f5da22b95479c99a5f49940d7ffc34e5b2e6cfdda6e22a879fb40 | b8afb220f97f5da22b95479c99a5f49940d7ffc34e5b2e6cfdda6e22a879fb40 | yes |
| 8192 | PROF | b8afb220f97f5da22b95479c99a5f49940d7ffc34e5b2e6cfdda6e22a879fb40 | b8afb220f97f5da22b95479c99a5f49940d7ffc34e5b2e6cfdda6e22a879fb40 | yes |
| 16384 | encode | 44b7ea8c33fddf189b663eb5f8dc9a8236b220eda8b6577e631bd6a277f27f0f | 44b7ea8c33fddf189b663eb5f8dc9a8236b220eda8b6577e631bd6a277f27f0f | yes |
| 16384 | PROF | 44b7ea8c33fddf189b663eb5f8dc9a8236b220eda8b6577e631bd6a277f27f0f | 44b7ea8c33fddf189b663eb5f8dc9a8236b220eda8b6577e631bd6a277f27f0f | yes |

## Synthetic kernel test (strata-vision-own-attn-test)

exit 0 (0 PASS, 77 SKIP = FA not available, else FAIL)

```
CUDA attention: min row cosine 0.999999974, relative rms error 0.00017: PASS
```

Revision: f60ce7a95 vision: CUDA attention launches whole waves of blocks
Build: build
Reader: build\bin\strata-vision.exe
Baseline: build-v0.2.25\bin\strata-vision.exe with STRATA_VIT_FA=0
Bench exit: 0
