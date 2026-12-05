Title: [Engine] Picture cache: PNGs by their pixels, a request's pictures kept until it ends, opt-in disk cache and manifest

## Problem and result

Agents and chat apps send every picture of a conversation again with every turn. The server's image encoder cache keeps the
64 most recently used pictures by the SHA-256 of the bytes sent to the reader. Five things cost time with many pictures:

1. The same screenshot in another file (another PNG compression level, other metadata) is a new picture and is encoded
   again.
2. A request with more tool pictures than the cache holds encodes the first ones twice: the tool pictures' check encodes
   each one, and the prompt's own encode finds the first ones evicted. With the test suite's fake reader, 100 tool pictures
   in one request are 136 encodes on v0.2.26 (`067c61cde`) and 100 on this branch (`test_vision_cache`).
3. A conversation with more than 64 pictures encodes its oldest ones again at every turn, though they fit its context: at
   the GPU reader's default of 1,024 tokens a picture, a 128K context holds about 128 screenshots and a 1M context about
   1,000.
4. Every encoded picture is gone after a restart.
5. A request's embeddings file is every picture's record copied together, written by the server and read whole by the engine
   at every turn, though a turn that continues the conversation reuses all of them. With 128 1080p screenshots in the
   history (about 1,020 tokens and 8 MiB a record at the default 1,024-token budget) that is about 1 GiB per turn.

After this PR:

- A PNG is known by its pixels (bit depth and color type from its header, and Pillow's decode: mode, size, palette,
  samples). The reader decodes a PNG to the same samples, so the same screenshot at another compression level or with other
  metadata is encoded once. Every other format, and a PNG Pillow cannot read, is still known by its bytes.
- The pictures a request finds or encodes stay in the cache until it has copied them, from the tool pictures' check on.
  A tool picture already in the cache no longer starts an on-demand (elastic) reader.
- Without `cache_mib` the cache keeps as many records as the pictures of a full context in every slot take
  (`max_context` x slots x `n_embd` x 4 bytes), never fewer than the 64 of before: a conversation whose pictures fit its
  context is not encoded again. This changes the default (see Compatibility).
- `timings` of an answer to a request with pictures add `vision_ms`, `vision_encoded` and `vision_cached`. A request without
  pictures gets none of them; the other fields are unchanged.
- Opt-in, `"cache_mib": N` in the `vision` section: the encoded pictures stay on disk across restarts, up to N MiB.
- Opt-in, with `cache_mib` and an engine that says `svem` in its `READY` line: the server sends a manifest that names the
  cached records instead of copying them, and the engine reads only the pictures past the part of the prompt it reuses.

Measured on this revision: Qwen4-35B-A3B (Unsloth UD-Q4_K_XL, the GGUF build at the `q4_lite` geometry), RTX 3090, Ryzen 9
5950X, Windows 11. Three servers one after another on the same run config: v0.2.26 (`067c61cde`), this branch without
`cache_mib`, and this branch with `"cache_mib": 8192`. The same GPU picture reader (built from `067c61cde`,
`vision.max_tokens` 1024), synthetic 1920 x 1080 text screenshots, temperature 0, 16 answer tokens. Wall time of the
requests as the client sees it; "encodes" from the new `timings` fields. The middle column's history rows and restart row
are from the last commit (the default cache sized by the context); the other rows are from `b7572deb7`, which the last
commit does not change (64 pictures or fewer, or `cache_mib`).

| case | v0.2.26 | this branch | this branch, `cache_mib` |
|---|---:|---:|---:|
| a 3840 x 2160 screenshot sent again as a PNG of another compression level | 0.87 s | 0.21 s, 0 encodes | 0.23 s, 0 encodes |
| 32 new screenshots, one request each | 25.06 s | 25.29 s | 25.75 s |
| the same 32 again | 15.40 s | 15.38 s, 0 encodes | 15.23 s, 0 encodes |
| the same 32 after a server restart | 26.64 s | 27.13 s, 32 encodes | 15.32 s, 0 encodes |
| 32 new tool pictures in one request | 19.59 s | 19.88 s | 21.48 s |
| first request of a history with 128 screenshots (32 seen before) | 69.84 s | 71.23 s, 96 encodes | 71.41 s, 96 encodes |
| follow-up question with that history, two turns | 21.08 / 20.61 s | 1.47 / 1.75 s, 0 encodes | 0.65 / 0.65 s, 0 encodes |
| one new screenshot added to that history | 21.90 s | 2.10 s, 1 encode | 1.39 s, 1 encode |

The follow-ups are where v0.2.26's cache runs out: 128 pictures do not fit its 64 records, so every turn encodes 64 of
them again (19.2 s of the 21 s). This branch keeps all 128 by default, since they fit the 262,144-token context, and
encodes none of them again; what is left is the copy of the 128 records (about 1 GiB) into one file per turn. With
`cache_mib` the engine gets the manifest instead and reads none of them again. A new
picture costs a little more with `cache_mib` (its record is moved into the folder and committed by a sidecar): up to
about 50 ms each here (32 new tool pictures: 21.48 against 19.88 s). With 100 tool pictures in one request the fake
reader of the tests counts 136 encodes on v0.2.26 and 100 on this branch; 32 stay below the default cache's 64, so that
row shows no difference.

## Related discussion

Issue #7898 (the picture reader's speed; it names this picture cache as a separate PR). The sister PR #7899 (draft, opt-in
fused CUDA attention) makes each new picture faster to encode; this PR changes what is encoded and copied and does not
depend on it. Scope agreement: pending in #7898.

## Approach

**What the reader is sent does not change.** `Vision.normalize` and the retry after `ERR cannot read the image` are as before,
and the bytes written to `<key>.img` are the same. The pixel identity only makes the cache key:

- PNG only. A PNG's samples are exact, so two PNGs with the same bit depth and color type (from the header) and the same
  mode, size, palette and samples in Pillow's decode hold the same image for the reader's stb_image as well. JPEG and GIF
  are decoded differently by the two (IDCT and upsampling, transparency and frame canvas), so a JPEG or a GIF stays known
  by its bytes. A PNG with other samples (for example the same picture as RGBA instead of RGB) is another key, even where
  the reader would see the same RGB.
- The digest of a file's bytes is kept with its picture, so a file seen before is found without a decode. A new PNG costs
  one decode: 27 ms at 1920 x 1080 and 83 ms at 3840 x 2160 (synthetic text screenshots of 3.4 and 4.7 MB, Pillow 13,
  Ryzen 9 5950X).

The engine's `img_keys=` are the first 16 hex digits of the key, as before; their values change from the normalized bytes'
hash to the new key. They only decide which conversation-cache checkpoints match a picture.

**A request's pictures.** `Service.prepare()` runs as one `Vision.request()`; every record the request finds or makes is
pinned until it ends, and trimming skips pinned records. `request()` takes no lock on the way in and only the encoder lock on
the way out, so the service FIFO is always taken before the encoder lock (the order `batch()` already uses).

**The default cache follows the context.** Without `cache_mib` the records stay in the reader's work folder until the
server stops, as before, but the limit is no longer 64 records. It is the bytes that the records of a full context of
image tokens in every slot take: `max_context` x slots x `n_embd` x 4, with `n_embd` from the reader's `READY` line and the
slots the engine runs (at least 1). Records count by their file size, the least recently used go first, a running
request's records stay, and the cache never keeps fewer than the 64 records of before. Why: at the default picture limit
of 1,024 tokens, 64 records hold 65,536 image tokens, half of a 128K context, so every conversation with more pictures
than that encoded its oldest ones at every turn. A picture that fits the context should be encoded once.

**The disk cache (opt-in).** Default `cache_mib` is 0: the cache is the server's own (above), in the reader's work folder,
no file is checked or moved. With `cache_mib` > 0 the records live in `vision-cache/<mmproj folder>_<mmproj name>` under
Strata's state folder:

- The key and the file digest also hold the reader's fingerprint: its program and the libraries beside it, the files its
  arguments name (path, size, mtime), its arguments and the environment switches it reads. Another reader build, mmproj,
  picture limit or the CPU reader in place of the GPU one does not find these records. Without the setting the server keeps
  sharing records between its GPU and CPU reader, as before.
- A record is moved into the folder, checked (an SVE1 record with the token count the reader answered) and committed by a
  `.json` sidecar written after it. A crash leaves an orphan or a `.tmp` that the next start removes. The size is checked
  at every use, the SHA-256 at the first use after a start; a changed record is encoded again.
- One server owns a folder (a lock file); a second one keeps its pictures as without the setting and says so in one line.

**The picture manifest (opt-in).** `GENI` / `BGENI` already name a file. An engine that says `svem` in `READY` also takes
`SVEM 1` and one `<n> <nx> <ny> <record path>` line per picture (`engine/include/strata/program/picture_records.hpp`). The
pictures' positions and conversation-cache keys come from the lines and `img_keys=`, which is required with a manifest. A
picture's rows are read once the reused prefix is known, and only for pictures that end past it, from a record whose header
matches its line. A record that cannot be read ends the request with an `ERR`. A file of SVE1 records is read as before.
The server sends a manifest only with `cache_mib` set and `svem` announced, and keeps the named records pinned until the run
ends. An older server never sends `SVEM`; an older engine does not say `svem` and gets the copy. A second `prepare()` of
one request (the Anthropic route without thinking) now drops the first pass's file and pins through `drop_embeddings()`.

Compatibility: without `cache_mib` the reader's inputs, the embeddings file and the engine's reads are as in v0.2.26
(`067c61cde`). What changes on that path: the first sight of a PNG costs one decode, `img_keys` have other values, a
request's pictures may keep the cache above its limit until the request ends, a cached tool picture starts no elastic
reader, `timings` gain three fields for requests with pictures, and `READY` gains the word `svem`. **The default cache
changes too:** it keeps a full context of pictures instead of 64 records, so it can take more temporary disk in the
reader's work folder (the system temp folder): up to `max_context` x slots x `n_embd` x 4 bytes. With an `n_embd` of
2,048 (Qwen4-35B-A3B) that is 8 KiB per context token: 1 GiB per slot at 128K, 4 GiB at 512K and 8 GiB at 1M, against
512 MiB for 64 records of 1,024 tokens. It is deleted when the server stops, as before; `cache_mib` sets its own budget
instead.

## Validation

**Passed** (this branch on v0.2.26 `067c61cde`, Windows 11, the Strata terminal's Python 3.12 with Pillow 13.0.0, Ryzen 9
5950X):

- `python -m unittest serve.test_vision_<name>` for all 14 `test_vision_*` modules: 137 tests, 4 skipped on Windows.
  `serve.test_frontend`: 26 tests. New: `test_vision_disk_cache`, `test_vision_manifest`, new cases in `test_vision_cache`
  (one of them: 130 pictures that fit the context are not encoded again, and a smaller context in two slots trims by bytes
  to its budget and keeps the newest records; with the old limit of 64 it fails with 66 encodes).
  The reader's input is checked byte for byte: a PNG, an RGBA PNG, two JPEGs of the same pixels and a GIF reach the fake
  reader exactly as they were sent. On `067c61cde` the 12 existing modules pass as well (115 tests, 4 skipped).
- `python -m unittest serve.test_server`: 459 tests, 1 failure, the same one as on `067c61cde` (see Failed).
- Same key, same record, with the real CPU reader (`strata-vision` built from `067c61cde`, no `--gpu`,
  `mmproj-Ornith-1.5-35B-BF16.gguf`, `--max-tokens 300`) on generated 448 x 448 text pictures: the same RGB picture as PNG
  at compression level 0, at level 9 and with a text chunk shares one key, and the three SVE1 records are byte-identical;
  an RGBA pair at levels 1 and 9 likewise. The RGBA picture (alpha gradient) gives the same record as the RGB one: the
  reader ignores alpha, so composing transparency onto a background before encoding would have changed the embeddings.
- `picture_records_test` (CPU build, MSVC 19.44): manifest lines, 7 bad lines refused, a record read only as the picture
  it names, a UTF-8 path with a space, a file of records that is not a manifest.
- CUDA builds of `strata` with this branch and with `067c61cde` (CUDA 13.5.37, MSVC 19.44, `-DSTRATA_ENABLE_CUDA=ON
  -DSTRATA_NATIVE_EXPERTS=ON -DCMAKE_CUDA_ARCHITECTURES=86`, Windows), at the geometries `q4_lite` (Qwen4-35B-A3B) and
  `flash_next`.
- The GPU run of the table (Qwen4-35B-A3B, `q4_lite` builds): every request answered, no `ERR`. With `cache_mib` (the
  branch engine says `svem`, so the server sends the manifest) a follow-up over 128 pictures has 0 encodes, 72 to 74 ms of
  prompt and 0.53 s of fixed cost besides prompt, decode and encodes, against 1.35 to 1.63 s on this branch without
  `cache_mib`, where the 128 records (about 1 GiB) are copied into one file. Answers compared byte for
  byte against v0.2.26: the history cases (first request, two follow-ups, a new picture) are identical on all three
  servers, and so is the first 4K picture without `cache_mib`. The 32-screenshot cases are not a usable byte check on
  this setup, because v0.2.26 does not repeat itself there: its own answers to the same 32 requests agree in 23 to 26 of
  32 between rounds. This branch agrees with v0.2.26 in the same range (23 to 26 of 32 without `cache_mib`, 24 of 32
  with it). The Qwen4 GGUF build needs `--spec 2` or more (its native pack refuses fewer), so the speculative windows
  are one candidate for that spread; not checked further. The 4K picture in another PNG file is the same picture by
  design: this branch reuses its record and answers as v0.2.26 did to the first file, while v0.2.26 encodes it again
  and answers differently. The last commit was measured again without `cache_mib` (the history rows and the restart
  row): the history answers are byte-identical to v0.2.26 again, and 24 of the 32 after the restart agree with it.

**Failed:**

- `serve.test_server.SharingTheGpu.test_before_load_reason_is_made_safe` (400 instead of 503). It fails the same way on
  `067c61cde` on this Windows machine; not touched by this PR.

**Not run:**

- The same GPU run with a `flash_next` model (Ornith-1.5-35B); the builds are there.
- HIP, SYCL and Metal builds of `generate.cpp` (no toolchain here). The manifest code is host C++ shared by all backends.
- Linux and macOS test runs (the folder lock uses `fcntl` there).

## Limits

- The pixel identity covers PNG only. The same picture as JPEG and PNG, or two JPEGs with other metadata, are still two
  pictures.
- The first sight of a PNG costs one decode in the server (see Approach), also without `cache_mib`.
- The disk cache's fingerprint names files by path, size and mtime, not by content; a file rewritten with the same size and
  time is not noticed.
- Records on disk are 4 bytes per token and embedding value (16 MiB at 2,048 tokens and an `n_embd` of 2,048).
- The manifest is only used with the disk cache. It could serve the default cache as well; that would change the default
  path and needs its own measurement.
- Not in this PR: the prompt scan for literal tags also searches every picture's `data:` URL (148 ms of 293 ms in
  `prepare()` for 128 screenshots on the development branch). That is a separate change.
