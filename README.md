# stemcut

Separa cualquier canción (**WAV, MP3**, FLAC, M4A, OGG, AIFF y hasta el audio de un video) en
stems — **voces, batería, bajo, guitarra, piano y "otros"** — desde la terminal. Todo corre en tu
máquina: sin cuentas, sin API keys, sin subir audio a ningún lado.

```bash
stemcut cancion.mp3
# stems/cancion/{vocals,drums,bass,other}.wav  + stemcut.json
```

Inspirado en [StemKit](https://github.com/danielravina/stemkit) (app de escritorio Electron que
separa canciones de YouTube). stemcut toma su motor de separación — Demucs + Mel-Band RoFormer
para voces — y lo lleva a una CLI pensada para procesar archivos locales en lote y para
automatizar (ver [Diferencias con StemKit](#diferencias-con-stemkit)).

## Instalación

Requiere Python 3.10+. Lo más limpio es instalarlo como herramienta aislada:

```bash
uv tool install git+https://github.com/<tu-usuario>/stemcut
```

o con pipx:

```bash
pipx install git+https://github.com/<tu-usuario>/stemcut
```

Para desarrollo, desde el repo:

```bash
uv venv && uv pip install -e ".[dev]"
```

**PyTorch y GPU** — se usa la GPU automáticamente cuando existe:

| Máquina | Qué hacer |
| --- | --- |
| Mac Apple Silicon | nada: usa MPS (GPU de Apple) |
| Linux / Windows con NVIDIA | nada en Linux (el `torch` de PyPI trae CUDA); en Windows instala el build CUDA desde [pytorch.org](https://pytorch.org/get-started/locally/) |
| Solo CPU (Linux) | opcional, ahorra ~2.5 GB: `uv pip install torch --index-url https://download.pytorch.org/whl/cpu` antes de instalar stemcut |

**ffmpeg** es opcional: sin él igual se leen WAV, FLAC, OGG, AIFF y MP3 (vía libsndfile). Con
ffmpeg en el `PATH` además se leen M4A/AAC, Opus y videos, y el remuestreo usa soxr.

`stemcut doctor` revisa todo esto de una vez.

## Uso

```bash
stemcut cancion.mp3                          # 4 stems con htdemucs (rápido)
stemcut cancion.mp3 --roformer               # voces con Mel-Band RoFormer (las más limpias)
stemcut cancion.mp3 --best                   # máxima calidad: htdemucs_ft + RoFormer
stemcut cancion.mp3 -m htdemucs_6s           # 6 stems: + guitar, piano

stemcut cancion.wav -p karaoke               # solo instrumental
stemcut cancion.wav -p two-stems -r          # voces + instrumental (suman exactamente el original)
stemcut cancion.wav -s vocals,no_drums       # salidas a medida
stemcut cancion.wav -s "rhythm=drums+bass"   # suma de stems → rhythm.wav

stemcut ~/Music/sets/ -o ~/Stems -f mp3      # carpeta completa (recursivo) a MP3 320
stemcut *.flac -f flac --bit-depth 24 --key  # FLAC 24-bit + tonalidad y código Camelot
```

Volver a correr el mismo comando **salta** las canciones ya separadas con la misma configuración
(útil para lotes que se interrumpen); `--force` las rehace. Un archivo roto no detiene el lote:
se reporta y el proceso sigue (código de salida 1 al final).

### Presets (`-p`)

| Preset | Escribe | Para qué |
| --- | --- | --- |
| `all` (default) | todos los stems del modelo | edición, remezcla |
| `karaoke` | `instrumental` | pistas de karaoke / backing tracks |
| `acapella` | `vocals` | acapellas para mashups |
| `two-stems` | `vocals` + `instrumental` | DJ: suman bit a bit el original |
| `drumless` | `no_drums` | bateristas que tocan encima |
| `drums-bass` | `drums_bass` | base rítmica |

### Salidas a medida (`-s`, separadas por coma)

- `vocals`, `drums`, `bass`, `other` (y `guitar`, `piano` con `-m htdemucs_6s`): stem directo del modelo.
- `instrumental`: la mezcla original menos las voces. `no_<stem>` (`no_drums`, `no_bass`, …): la
  mezcla menos ese stem. Restar de la mezcla hace que el stem y su complemento **nulifiquen
  perfectamente** contra el original, y necesita una sola pasada de modelo: `-r -p karaoke` ni
  siquiera carga Demucs.
- `nombre=a+b`: suma de stems escrita como `nombre.<ext>`.

### Formatos

| `-f` | Default | Notas |
| --- | --- | --- |
| `wav` | float 32-bit | nunca recorta: los stems pueden pasar 0 dBFS legítimamente |
| `wav --bit-depth 16/24` | | |
| `flac` | 24-bit | |
| `mp3` | 320 kbps (`--bitrate`) | encoder LAME vía `lameenc`, no requiere ffmpeg |

En formatos enteros (todo menos WAV float), si algún stem supera 0 dBFS se aplica **la misma
ganancia a todos los stems de la canción** (no un limitador por stem), así siguen balanceados y
sumables; queda registrado en `gain_db` del manifest.

## Modelos y calidad

| Modelo | Descarga | Stems | Voces | Batería | Bajo | Otros | Instrumental | Velocidad CPU* |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `htdemucs` (default) | 81 MB | 4 | 11.25 | 14.51 | 10.03 | 10.49 | 19.14 | 2.9× |
| `-m htdemucs_ft` | 321 MB | 4 | 11.61 | 14.93 | 10.18 | 10.69 | 19.50 | 0.72× |
| `--roformer` (+ htdemucs) | +913 MB | 4 | **14.31** | 14.48 | 10.04 | 10.49 | **22.20** | 0.27× |
| `--best` (ft + roformer)† | 1.2 GB | 4 | **14.31** | 14.93 | 10.18 | 10.69 | **22.20** | ~0.2× |

SDR en dB (más alto = mejor), medido con [`scripts/benchmark.py`](scripts/benchmark.py) sobre 3
segmentos de ~48 s del split de **test** de MUSDB18 (BKS – *Too Much*, Juliet's Rescue –
*Heartbeats*, The Mountaineering Club – *Mallory*). Es una muestra chica: sirve para comparar
motores entre sí, no como cifra de paper.
\* CPU x86 de 4 núcleos, sin GPU (velocidad = segundos de audio procesados por segundo de
cómputo: 2.9× = una canción de 4 min en ~1.5 min; 0.27× = ~15 min). Con GPU (CUDA/MPS) es
bastante más rápido; no está medido aquí.
† Fila derivada, no corrida aparte: `--best` usa las voces del RoFormer y el resto de
`htdemucs_ft`, así que hereda esas columnas; la velocidad es la suma estimada de ambas pasadas.

Lectura rápida: **el RoFormer suma ~3 dB de SDR en voces e instrumental** (en separación de
fuentes, 3 dB es un salto grande), pero en CPU es lento. Si no tienes GPU,
`htdemucs` es el punto dulce, y `-r -p karaoke` / `-p acapella` corren solo el RoFormer.

`htdemucs_ft` (321 MB, ~4× más lento que htdemucs) da stems algo más limpios;
`htdemucs_6s` (53 MB) agrega guitarra y piano (el piano es el stem más débil). Los pesos se
bajan una sola vez al caché de Hugging Face (`~/.cache/huggingface`, configurable con `HF_HOME`)
o por adelantado con `stemcut download roformer htdemucs_ft`. `stemcut models` muestra qué
está descargado.

## Automatización: `--json`

Con `--json` stdout es un stream de eventos JSON (uno por línea) y el código de salida dice si
algo falló — fácil de consumir desde un script, n8n, un worker o un agente:

```bash
stemcut cancion.mp3 -p two-stems --key --json
```

```json
{"type": "start", "files": 1, "model": "htdemucs", "roformer": false, "device": "cpu", "outputs": ["vocals", "instrumental"], ...}
{"type": "file", "index": 1, "total": 1, "input": "cancion.mp3"}
{"type": "progress", "stage": "stems", "pct": 42}
{"type": "stem", "name": "vocals", "path": "stems/cancion/vocals.wav"}
{"type": "stem", "name": "instrumental", "path": "stems/cancion/instrumental.wav"}
{"type": "done", "input": "cancion.mp3", "out_dir": "stems/cancion", "files": {...}, "key": {"name": "A minor", "camelot": "8A", ...}, "seconds": 18.0}
{"type": "summary", "ok": 1, "skipped": 0, "failed": 0, "seconds": 18.4}
```

Códigos de salida: `0` todo ok · `1` algún archivo falló · `2` error de uso · `130` cancelado.

Cada canción además deja un `stemcut.json` con duración, tonalidad, archivos, dispositivo,
tiempo y la configuración exacta usada.

## Cómo funciona

```
input (wav/mp3/…) ──► ffmpeg o libsndfile ──► 44.1 kHz estéreo float32
                                                   │
                       ┌───────────────────────────┴───────────────────────────┐
                       ▼ (--roformer y se piden voces)                         ▼ (resto de stems)
         Mel-Band RoFormer (vocals, fp16 en GPU)                demucs htdemucs / _ft / _6s
                       └───────────────────────────┬───────────────────────────┘
                                                   ▼
            salidas: stem · mezcla − stem · suma de stems ──► wav / flac / mp3 (escritura atómica)
                                                   └──► stemcut.json (+ tonalidad Krumhansl / Camelot)
```

- Los modelos se cargan **una vez por ejecución** y quedan residentes para todo el lote.
- En GPU, la pista completa queda en RAM y solo los chunks pasan por la GPU (menos VRAM).
- Si MPS falla a mitad de canción (ops sin kernel en Apple GPU), se sigue en CPU automáticamente.
- Archivos escritos de forma atómica (`.part` + rename): una ejecución cortada nunca deja un
  stem a medias que parezca terminado.

## Diferencias con StemKit

Se tomó de StemKit: la combinación de motores (RoFormer para voces + htdemucs para el resto), el
código del modelo Mel-Band RoFormer parchado para Apple Silicon, su loop de inferencia por
chunks, el fallback MPS→CPU, la liberación de memoria entre fases, la detección de tonalidad y
el protocolo de eventos JSON.

Lo que cambia:

| | StemKit | stemcut |
| --- | --- | --- |
| Interfaz | app Electron + React, fuente YouTube | CLI, archivos locales y carpetas, lotes |
| Demucs | 4.0 con pesos pickle de `dl.fbaipublicfiles.com` y un *shim* `weights_only=False` | 4.1: pesos **safetensors** desde Hugging Face, sin pickle |
| Progreso Demucs | monkeypatch de las barras tqdm internas | callback nativo de `apply_model` |
| Checkpoint RoFormer | descarga HTTP propia, `torch.load(weights_only=False)` | revisión fijada en HF, verificación SHA-256, `weights_only=True` (nunca ejecuta código del checkpoint) |
| Normalización | mezcla sin estandarizar | misma estandarización media/desvío que el `Separator` oficial de Demucs |
| Modelos | un proceso Python por canción | modelos residentes durante todo el lote |
| Instrumental | suma de stems en el reproductor | `mezcla − voces`: nulifica exacto, 1 sola pasada con `-r` |
| Extras | reproductor, pitch shift, export | presets de salida, sumas a medida, `no_<stem>`, Camelot, skip de lo ya hecho, manifest |

## Desarrollo

```bash
uv venv && uv pip install -e ".[dev]"
pytest                                    # tests unitarios (motores falsos, sin descargas)
STEMCUT_TEST_MODELS=1 pytest tests/test_models.py   # punta a punta con modelos reales
ruff check . && ruff format --check .
python scripts/benchmark.py RUTA_MUSDB --roformer   # SDR contra stems de referencia
```

```
src/stemcut/
  cli.py          argumentos, subcomandos (models, doctor, download), códigos de salida
  pipeline.py     orquestación por archivo, skip, clipping, manifest
  plan.py         presets y salidas (stem / mezcla − stem / suma)
  audio.py        decode (ffmpeg | libsndfile) y escritura atómica wav/flac/mp3
  engines/        demucs_engine.py · roformer_engine.py
  key.py          tonalidad Krumhansl-Kessler + Camelot
  report.py       salida humana (barras) y eventos JSON
  vendor/         Mel-Band RoFormer parchado (MIT, ver THIRD_PARTY_NOTICES.md)
scripts/benchmark.py
```

## Notas

- Las únicas conexiones de red son la descarga de pesos desde Hugging Face la primera vez que
  usas cada modelo. Tu audio nunca sale de la máquina.
- Separar música con derechos de autor para uso personal o práctica es una cosa; publicar los
  stems es otra: revisa los derechos antes de distribuir.
- Licencia MIT. Código de terceros y pesos: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
