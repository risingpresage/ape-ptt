<div align="center">
  <img src="assets/banner.jpg" alt="ape-ptt" width="720">
</div>

# ape-ptt

A zero-idle-CPU, live-typing push-to-talk daemon for Linux and Windows written in Go. It runs NVIDIA's 0.6B streaming Nemotron ASR model (`sherpa-onnx` INT8) locally on CPU, passively saves `.wav` + NeMo `manifest.jsonl` clips for fine-tuning, and includes an opt-in seam for any OpenAI-compatible LLM endpoint.

`./scripts/check.sh` runs `gofmt`, `go vet`, `go test -race ./...`, and a full CGO build.

## Measured Results

Measured on an Intel Core i7-10700K (16 threads, 3.80 GHz), `NumThreads=4`, CPU-only INT8 (`sherpa-onnx-go` v1.13.8):

| Model / Chunk | Audio | Elapsed | RTF | Load Time | Idle RSS | Idle CPU |
|---|---:|---:|---:|---:|---:|---:|
| `nemotron-speech-streaming-en-0.6b-160ms-int8` | 24.64s | 13.994s | 0.568 | 2.28s | ~900 MB | 0.0% |
| `nemotron-speech-streaming-en-0.6b-560ms-int8` | 24.64s | 4.792s | 0.194 | 2.02s | ~922 MB | 0.0% |

Why `560ms` is ~3x faster than `160ms`: running the 600M-parameter FastConformer encoder 3.5x fewer times per second lets the CPU batch more frames per forward pass, cutting compute overhead from `0.568` RTF to `0.194` RTF (~5.1x real time).

## Architecture

1. **Native OS input watcher:**
   - **Linux:** USB-hotplug `evdev` watcher scanning `/dev/input/event*` for `KEY_F13` (`183`) and auto-reattaching after unplug/replug.
   - **Windows:** Win32 `GetAsyncKeyState` listener (`VK_F13` / `124` by default).
2. **Continuous audio capture with pre-roll ring buffer:**
   - **Linux:** Long-running `parec` against `--audio-source` (e.g. `easyeffects_source` or `default`) with automatic restart after device hotplug/failure.
   - **Windows:** Native `winmm.dll` `waveIn*` 16 kHz mono capture (zero external tools required), also supervised and restarted if the device stalls.
   - Keeps a lightweight ring buffer of the last `--preroll-ms` (default `250`, `0` disables) prepended to the recognizer stream and saved WAV on key press so first syllables are not clipped.
3. **Local streaming ASR:** Feeds 16 kHz mono PCM into `sherpa-onnx`'s cache-aware FastConformer-RNNT transducer.
4. **Hot-reloaded context profiles:** Applies case-insensitive word-boundary replacements from `glossary.json` (checked via `stat` mtime on key press — edit without restarting). Flat maps and structured `global` + `profiles` are both supported; active-window profiles match against `app + title` with a 30ms-capped lookup and can override rules and set `newline_mode`.
5. **Keystroke injection & voice formatting:**
   - **Linux:** `ydotool` (`ydotoold`) for Wayland, XWayland, and Electron compatibility.
   - **Windows:** Win32 `SendInput` Unicode injection (`KEYEVENTF_UNICODE`).
   - Spoken `new line` / `new paragraph` emit real Return keys (`Shift+Enter` in profiles with `newline_mode: "shift_enter"`, e.g. Discord/Slack); `scratch that` acts immediately while F13 is still held, deleting the utterance (or the previous utterance if spoken standalone within 5s in the same window) so you can keep dictating a replacement without releasing the key.
   - Smart inter-utterance spacing inserts a leading space when consecutive utterances in the same window within 30s would otherwise concatenate.
   - Local stutter deduplication (`--dedup-stutter`, default `true`), muted-mic alert after >1.5s of near-silence, and opt-in hybrid tap-toggle (`--tap-toggle`, default `false`).
6. **Optional LLM seam (`PostProcessor`):**
   - `--llm-url` unset (default): types live as you speak with zero external calls.
   - `--llm-url` set: decodes silently while held, sends the final transcript once on release to any OpenAI-compatible `/v1/chat/completions` endpoint (local Ollama/`llama-server`/vLLM or remote API), and types the result in one shot. Falls back to raw text on any error or timeout.
7. **Passive NeMo dataset capture:** On key release, writes 16 kHz mono `.wav` clips and appends NeMo-format `manifest.jsonl` rows in a background goroutine.
8. **CPU-pressure resilience:** The key-event loop never runs ASR, typing, or LLM work. Utterances finalize asynchronously in a serialized order while the next press is captured immediately and buffered, pending live-typing snapshots coalesce instead of queueing up, idle capture is allocation-free, and external `ydotool` calls are bounded by timeouts.

## Local-first, with an optional LLM seam

- By default (`--llm-url` unset), `ape-ptt` runs 100% locally with append-only live typing, active-window glossary profiles, spoken formatting macros, and hot-reloaded `glossary.json` rules for domain jargon and names.
- When you want contextual rewriting, set `--llm-url` to any OpenAI-compatible `/v1/chat/completions` endpoint (local Ollama/`llama-server`/vLLM or remote API) with automatic raw-text fallback.

### Glossary profiles

`glossary.json` stays backward-compatible with a flat `{"from": "to"}` map. Structured format:

```json
{
  "global": { "open code": "opencode", "cpu": "CPU" },
  "profiles": [
    {
      "match": "(kitty|vscode|jetbrains|terminal)",
      "newline_mode": "enter",
      "rules": { "sass": "SaaS" }
    },
    {
      "match": "discord|slack",
      "newline_mode": "shift_enter",
      "rules": { "brb": "be right back" }
    }
  ]
}
```

Profile `match` is a case-insensitive regex tested against `app + " " + title`. Matching profiles are merged over `global` (profile keys win conflicts) and applied longest-first deterministically per utterance.

### Flags

- `--preroll-ms` (default `250`): pre-roll ring buffer size in ms; `0` disables.
- `--dedup-stutter` (default `true`): collapse consecutive repeated words and 2-3 word stutters.
- `--tap-toggle` (default `false`): hybrid short-tap (<280ms) hands-free toggle vs. hold push-to-talk.
- `--audio-source`, `--glossary`, `--dataset-dir`, `--key-code`, `--chunk-ms`, `--blank-penalty`, `--model-dir`, `--punct-dir`, `--vad-model`, `--llm-url`, `--llm-model`, `--llm-prompt`, `--llm-timeout`: existing options unchanged.

## Quick start

Requirements: Linux (`input` group for `/dev/input/event*`), `parec`, `ydotool` + `ydotoold`, Go 1.22+ with `gcc`.

```bash
# 1. Download the 560ms INT8 streaming model
mkdir -p ~/.local/share/ape-ptt/models
cd ~/.local/share/ape-ptt/models
curl -LO https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemotron-speech-streaming-en-0.6b-560ms-int8-2026-04-25.tar.bz2
tar -xjf sherpa-onnx-nemotron-speech-streaming-en-0.6b-560ms-int8-2026-04-25.tar.bz2

# 2. Build
cd /path/to/ape-ptt
mkdir -p lib
cp "$(go list -m -f '{{.Dir}}' github.com/k2-fsa/sherpa-onnx-go-linux)/lib/x86_64-unknown-linux-gnu/"*.so lib/
CGO_ENABLED=1 go build -ldflags "-extldflags '-Wl,-rpath,'\"$(pwd)/lib\"" -o ape-ptt .

# 3. Smoke test on a WAV file
./ape-ptt --test ~/.local/share/ape-ptt/models/sherpa-onnx-nemotron-speech-streaming-en-0.6b-560ms-int8-2026-04-25/test_wavs/0.wav
```

### systemd user service

```ini
[Unit]
Description=ape-ptt live-typing push-to-talk daemon
After=pipewire.service pipewire-pulse.service graphical-session.target

[Service]
Type=simple
ExecStart=/path/to/ape-ptt --audio-source easyeffects_source
Restart=on-failure
RestartSec=2

[Install]
WantedBy=default.target
```

### Windows

No external audio or typing binaries are required on Windows (uses native `winmm.dll` and `user32.dll`).

```powershell
# 1. Download and extract the 560ms INT8 model to %LOCALAPPDATA%\ape-ptt\models\
# 2. Build (requires Go 1.22+ and MinGW gcc for CGO):
$dllDir = Join-Path (go list -m -f '{{.Dir}}' github.com/k2-fsa/sherpa-onnx-go-windows) "lib\x86_64-pc-windows-gnu"
Copy-Item "$dllDir\*.dll" .
$env:CGO_ENABLED = "1"
go build -o ape-ptt.exe .

# 3. Run (defaults to VK_F13 = 124, default Windows mic)
.\ape-ptt.exe
```

### Optional OpenAI-compatible LLM seam

Local private endpoint (Ollama / `llama-server` / vLLM, no API key required):

```bash
./ape-ptt --llm-url http://127.0.0.1:11434/v1 --llm-model llama3.2
```

Remote endpoint:

```bash
export APE_PTT_LLM_URL="https://api.openai.com/v1"
export APE_PTT_LLM_MODEL="gpt-4o-mini"
export APE_PTT_LLM_API_KEY="sk-..."
./ape-ptt
```

Test the endpoint directly:

```bash
./ape-ptt --llm-url http://127.0.0.1:11434/v1 --llm-model llama3.2 --test-llm "building a sass product"
```

## Verification

```bash
./scripts/check.sh
```
