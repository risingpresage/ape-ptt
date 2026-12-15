# ape-ptt

Zero-idle-CPU, live-typing push-to-talk daemon for Linux/Wayland written in Go. Runs NVIDIA's 0.6B streaming Nemotron ASR model (`sherpa-onnx` INT8) locally on CPU, passively saves `.wav` + NeMo `manifest.jsonl` clips for your own fine-tuning, and includes an opt-in seam for any OpenAI-compatible LLM endpoint.

## Why
- **Fast on CPU:** `0.194` RTF on an Intel i7-10700K (~5x faster than real time) using `nemotron-speech-streaming-en-0.6b-560ms-int8`.
- **0% idle CPU:** Blocks on kernel `evdev` reads until your push-to-talk key (`KEY_F13` by default) is pressed, with automatic USB hotplug reconnect.
- **Hot-reloaded glossary:** Case-insensitive word-boundary replacements (`glossary.json`) reload on key press with no restart.
- **Passive dataset capture:** Writes 16 kHz mono `.wav` clips and NeMo-ready `manifest.jsonl` entries in a background goroutine.
- **Optional LLM seam:** Point `--llm-url` / `APE_PTT_LLM_URL` at any OpenAI-compatible `/v1/chat/completions` endpoint (local Ollama / `llama-server` / vLLM or remote APIs) to polish punctuation and contextual homophones on release. Leave unset for instant live streaming typing.

## Requirements
- Linux with `evdev` read access (`input` group)
- PipeWire / PulseAudio (`parec`)
- `ydotool` + running `ydotoold` daemon
- Go 1.22+ with CGO enabled (`gcc`)

## Quickstart

1. Download the streaming model:
```bash
mkdir -p ~/.local/share/ape-ptt/models
cd ~/.local/share/ape-ptt/models
curl -LO https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemotron-speech-streaming-en-0.6b-560ms-int8-2026-04-25.tar.bz2
tar -xjf sherpa-onnx-nemotron-speech-streaming-en-0.6b-560ms-int8-2026-04-25.tar.bz2
```

2. Build (linking against `sherpa-onnx-go-linux` shared libs):
```bash
mkdir -p lib
cp "$(go list -m -f '{{.Dir}}' github.com/k2-fsa/sherpa-onnx-go-linux)/lib/x86_64-unknown-linux-gnu/"*.so lib/
CGO_ENABLED=1 go build -ldflags "-extldflags '-Wl,-rpath,'\"$(pwd)/lib\"" -o ape-ptt .
```

3. Test on a WAV file:
```bash
./ape-ptt --test ~/.local/share/ape-ptt/models/sherpa-onnx-nemotron-speech-streaming-en-0.6b-560ms-int8-2026-04-25/test_wavs/0.wav
```

4. Optional glossary (`~/.config/ape-ptt/glossary.json`, see `glossary.example.json`).

## Optional LLM Post-Processing Seam

By default (`--llm-url` empty), `ape-ptt` types live as you speak.

When `--llm-url` (or `APE_PTT_LLM_URL`) is set, `ape-ptt` still decodes in real time while you hold the key, sends the final transcript to your endpoint on release, and types the cleaned result in one shot (falling back to the raw transcript on any error/timeout).

Local private endpoint (e.g. Ollama, no API key needed):
```bash
./ape-ptt --llm-url http://127.0.0.1:11434/v1 --llm-model llama3.2
```

Remote OpenAI-compatible endpoint:
```bash
export APE_PTT_LLM_URL="https://api.openai.com/v1"
export APE_PTT_LLM_MODEL="gpt-4o-mini"
export APE_PTT_LLM_API_KEY="sk-..."
./ape-ptt
```

Test your LLM endpoint directly:
```bash
./ape-ptt --llm-url http://127.0.0.1:11434/v1 --llm-model llama3.2 --test-llm "building a sass product"
```
