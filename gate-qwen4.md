# GPU-Gate vision-picture-cache, qwen4 (04.12.2026 19:49)

Config `<local path>` (Kopien in `<local path>`), Port 18097, --parallel 1, temperature 0, Bildleser main-Build. Rest = Wall - prompt_ms - predicted_ms - vision_ms. "= main": Antworten bytegleich.

| Server | Fall | Anfragen | Wall (s) | Rest (s) | prompt_ms | vision_ms | encoded | cached | = main | richtig | Fehler |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| main | a: neues 4K-PNG | 1 | 3.16 | 2.65 | 378.4 | None | None | None | None | False |  |
| main | b: gleiche Pixel, PNG-Stufe 1 | 1 | 0.87 | 0.39 | 378.1 | None | None | None | None | False |  |
| main | c1: 32 Screenshots | 32 | 25.06 | 10.92 | 12467.9 | None | None | None | None | False |  |
| main | c2: dieselben 32 noch einmal | 32 | 15.4 | 1.15 | 12604.3 | None | None | None | None | False |  |
| main | d: nach Neustart, 32 noch einmal | 32 | 26.64 | 12.22 | 12700.2 | None | None | None | None | False |  |
| main | e: 32 Tool-Bilder, 1 Anfrage | 1 | 19.59 | 10.17 | 9297.2 | None | None | None | None | None |  |
| main | f0: Verlauf mit 128 Bildern aufbauen | 1 | 69.84 | 31.09 | 38711.2 | None | None | None | None | True |  |
| main | f1: Folgefrage | 1 | 21.08 | 20.97 | 73.2 | None | None | None | None | True |  |
| main | f2: Folgefrage | 1 | 20.61 | 20.5 | 71.8 | None | None | None | None | True |  |
| main | f3: ein neues Bild im Verlauf | 1 | 21.9 | 21.37 | 496.5 | None | None | None | None | True |  |
| default | a: neues 4K-PNG | 1 | 2.28 | 1.42 | 375.1 | 345.0 | 1.0 | 0.0 | True | False |  |
| default | b: gleiche Pixel, PNG-Stufe 1 | 1 | 0.21 | 0.08 | 17.0 | 0.0 | 0.0 | 1.0 | False | False |  |
| default | c1: 32 Screenshots | 32 | 25.29 | 1.66 | 12540.2 | 9594.0 | 32.0 | 0.0 | False | False |  |
| default | c2: dieselben 32 noch einmal | 32 | 15.38 | 1.14 | 12627.2 | 0.0 | 0.0 | 32.0 | False | False |  |
| default | d: nach Neustart, 32 noch einmal | 32 | 26.73 | 3.04 | 12524.0 | 9559.0 | 32.0 | 0.0 | False | False |  |
| default | e: 32 Tool-Bilder, 1 Anfrage | 1 | 19.88 | 0.87 | 9283.9 | 9615.0 | 32.0 | 0.0 | False | None |  |
| default | f0: Verlauf mit 128 Bildern aufbauen | 1 | 71.13 | 3.32 | 38710.3 | 29059.0 | 96.0 | 32.0 | True | True |  |
| default | f1: Folgefrage | 1 | 21.18 | 1.89 | 74.0 | 19174.0 | 64.0 | 64.0 | True | True |  |
| default | f2: Folgefrage | 1 | 21.56 | 2.26 | 77.1 | 19178.0 | 64.0 | 64.0 | True | True |  |
| default | f3: ein neues Bild im Verlauf | 1 | 22.05 | 2.05 | 493.4 | 19459.0 | 65.0 | 64.0 | True | True |  |
| cache | a: neues 4K-PNG | 1 | 2.31 | 1.45 | 382.2 | 340.0 | 1.0 | 0.0 | False | False |  |
| cache | b: gleiche Pixel, PNG-Stufe 1 | 1 | 0.23 | 0.1 | 17.5 | 0.0 | 0.0 | 1.0 | False | False |  |
| cache | c1: 32 Screenshots | 32 | 25.75 | 1.77 | 12834.6 | 9571.0 | 32.0 | 0.0 | False | False |  |
| cache | c2: dieselben 32 noch einmal | 32 | 15.23 | 0.85 | 12733.3 | 0.0 | 0.0 | 32.0 | False | False |  |
| cache | d: nach Neustart, 32 noch einmal | 32 | 15.32 | 1.05 | 12669.8 | 0.0 | 0.0 | 32.0 | False | False |  |
| cache | e: 32 Tool-Bilder, 1 Anfrage | 1 | 21.48 | 2.34 | 9442.8 | 9573.0 | 32.0 | 0.0 | True | None |  |
| cache | f0: Verlauf mit 128 Bildern aufbauen | 1 | 71.41 | 2.92 | 39422.9 | 29022.0 | 96.0 | 32.0 | True | True |  |
| cache | f1: Folgefrage | 1 | 0.65 | 0.53 | 73.8 | 0.0 | 0.0 | 128.0 | True | True |  |
| cache | f2: Folgefrage | 1 | 0.65 | 0.53 | 72.4 | 0.0 | 0.0 | 128.0 | True | True |  |
| cache | f3: ein neues Bild im Verlauf | 1 | 1.39 | 0.55 | 496.8 | 306.0 | 1.0 | 128.0 | True | True |  |
