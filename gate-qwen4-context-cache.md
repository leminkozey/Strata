# GPU-Gate vision-picture-cache, qwen4, Grenze nach dem Kontext

Server default (Zweig ohne vision.cache_mib), Port 18097, --parallel 1, temperature 0. "= main": Antworten bytegleich mit den main-Zeilen des vollen Laufs.

| Server | Fall | Anfragen | Wall (s) | Rest (s) | prompt_ms | vision_ms | encoded | cached | = main | richtig | Fehler |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| default | c1: 32 Screenshots | 32 | 36.12 | 12.33 | 12678.4 | 9649.0 | 32.0 | 0.0 | False | False |  |
| default | f0: Verlauf mit 128 Bildern aufbauen | 1 | 71.23 | 3.28 | 38891.1 | 29016.0 | 96.0 | 32.0 | True | True |  |
| default | f1: Folgefrage | 1 | 1.47 | 1.35 | 75.9 | 0.0 | 0.0 | 128.0 | True | True |  |
| default | f2: Folgefrage | 1 | 1.75 | 1.63 | 73.8 | 0.0 | 0.0 | 128.0 | True | True |  |
| default | f3: ein neues Bild im Verlauf | 1 | 2.1 | 1.25 | 501.8 | 304.0 | 1.0 | 128.0 | True | True |  |
| default | d: nach Neustart, 32 noch einmal | 32 | 27.13 | 3.03 | 12636.6 | 9688.0 | 32.0 | 0.0 | False | False |  |
