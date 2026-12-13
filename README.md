# local-server

OpenAI-compatible server for Qwen4-35B-A3B on a 16 GB GPU, written in Rust on top of llama.cpp.
It is made for coding tools such as OpenCode: streaming, tool calls, thinking, images and a
128k context.

The model is bigger than the GPU, so part of each layer (the "expert" weights) stays in system
memory and runs on the CPU. The server picks that split itself.

## Requirements

- NVIDIA GPU with 16 GB, and about 22 GB of free system memory
- CUDA in `/opt/cuda` (change `.cargo/config.toml` if yours is elsewhere)
- Rust, CMake and Clang to build

Built and tested with an RTX 5070 Ti, a Ryzen 9 9950X and 30 GB of RAM on Linux.

## Model files

From [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), all in one
folder:

| File | Size | Needed for |
|---|---|---|
| `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` | 20.5 GB | the model |
| `Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` | 11.5 GB | the model |
| `mmproj-F16.gguf` | 0.9 GB | images (optional) |

The default folder is `/run/media/rana/DEV/code/experment/bug-ai/llm`. For another one, pass
`--model` with the path of the first file, or set `LOCAL_SERVER_MODEL`.

## Run

```sh
cargo run --release
```

Wait for `Ready on http://127.0.0.1:8080/v1`. Ctrl+C stops it; press twice to quit while an
answer is still streaming.

| Setting | Value |
|---|---|
| Base URL | `http://127.0.0.1:8080/v1` |
| Model | `qwen4-35b` |
| API key | anything (it is not checked) |

Quick check:

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hello"}]}'
```

## Use with OpenCode

`~/.config/opencode/opencode.json` (OpenCode 2.5):

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "local/qwen4-35b",
  "tool_output": { "max_lines": 800, "max_bytes": 20480 },
  "providers": {
    "local": {
      "name": "Local server",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": { "baseURL": "http://127.0.0.1:8080/v1" },
      "models": {
        "qwen4-35b": {
          "name": "Qwen4 35B (local)",
          "modelID": "qwen4-35b",
          "compatibility": { "reasoningField": "reasoning_content" },
          "capabilities": { "tools": true, "input": ["text", "image"], "output": ["text"] },
          "limit": { "context": 131072, "output": 16384 }
        }
      }
    }
  }
}
```

After changing it, run `opencode service restart`.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--model` | see "Model files" | GGUF file (the first one if split) |
| `--name` | `qwen4-35b` | Model name reported to clients |
| `--host` | 127.0.0.1 | There is no authentication, so keep it local |
| `--port` | 8080 | |
| `--ctx` | 131072 | Context size in tokens |
| `--cpu-moe` | 26 | Layers whose expert weights stay in RAM; raised until the GPU has room |
| `--threads` | 12 | CPU threads |
| `--mtp` | 2 | Tokens guessed per step by the built-in predictor; 0 turns it off |
| `--kv` | q8 | Precision of the attention cache; `f16` takes twice the GPU memory |
| `--old-thinking` | 1000 | Characters kept of the thinking in earlier messages, to save context |
| `--mmproj` | `mmproj-F16.gguf` next to the model | Image projector |
| `--no-vision` | off | Do not load the image projector |
| `--mmproj-gpu` | off | Read images on the GPU; takes memory from the model (untested) |
| `--verbose` | off | Show llama.cpp's log |

## API

`POST /v1/chat/completions` (streaming or not), `GET /v1/models`, `GET /health`.

| Feature | Details |
|---|---|
| Tools | OpenAI `tools` and `tool_calls`; `tool_choice: "none"` hides the tools |
| Thinking | Returned as `reasoning_content`, apart from the answer |
| `reasoning_effort` | `off`, `low`, `high` (default), `xhigh` |
| Images | `image_url` with a base64 `data:` URL, PNG or JPEG, also in tool results |
| Sampling | `temperature` (1.0), `top_k` (20), `top_p` (0.95), `min_p`, `seed`, penalties |
| Limits | `max_tokens`, `max_completion_tokens`, `stop` |
| Template | `chat_template_kwargs` is passed to the model's chat template |
| Too long | HTTP 400 with code `context_length_exceeded` |

## Speed

Measured on the machine above with a 128k context:

| What | Result |
|---|---|
| Writing an answer | about 80 to 120 tokens/s |
| Reading a long new prompt | about 1,000 to 1,200 tokens/s |
| Follow-up in the same conversation | only the new part is read |
| Reading an image | about 3 seconds |

Each request logs one line:

```
prompt 8147 (7593 cached, read at 227 tok/s) | answer 120 at 97.1 tok/s | MTP 71/98
```

`MTP 71/98` means 71 of the 98 guessed tokens were right. "Read at" is only meaningful when many
tokens were new.

## Limits

- One request at a time; others wait in a queue.
- One conversation is cached. A request from a different conversation in between means the next
  one reads its whole history again.
- Reads images but cannot create them. No WebP, video or audio.
- `response_format` and forced `tool_choice` are ignored.
- Text in a message that spells a control token, such as `<|im_end|>`, is treated as that token.

## If something goes wrong

| Problem | What to do |
|---|---|
| `Did not fit ...; moving more to RAM` at start | Normal: it is looking for the split that fits |
| `could not load the model` | Close programs that use the GPU, or lower `--ctx` |
| `cannot listen on 127.0.0.1:8080` | Another server is running; stop it or pass `--port` |
| The server dies while answering | Another program took GPU memory; start it again |
| The model forgets why it did something | Raise `--old-thinking`, for example to 4000 |

## Development

```sh
cargo test --release
cargo clippy --release
```

[CONTEXT.md](CONTEXT.md) explains how it works inside and why.
