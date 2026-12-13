# Project context

Read this before changing the code. [README.md](README.md) covers how to use the server.

## Goal

Run Qwen4-35B-A3B locally, as fast as possible, as the model behind a coding tool (OpenCode).
The context size was chosen as 128k: 256k worked but is not needed.

## The machine

Ryzen 9 9950X, RTX 5070 Ti (16 GB), 30 GB RAM, CachyOS Linux with KDE Plasma on Wayland. The
desktop shares the GPU, so a browser or editor takes some of its memory.

## The model

- Qwen4-35B-A3B, GGUF architecture `qwen4exp`, quantisation UD-IQ4_XS.
- Hybrid: attention layers plus recurrent state. The attention cache can be cut at any position;
  the recurrent state cannot be rewound. Much of the engine exists because of this.
- The second file (11.5 GB) is mostly a per-layer embedding table that stays in mapped memory.
- Has its own MTP head for speculative decoding.
- Positions are multi-dimensional (IMRoPE): an image takes fewer positions than cache cells.
- Takes text and images; writes only text.

## Code

The model files are in `llm/`, which git ignores. The default path is fixed when the program is
built, from the project folder.

| File | Contents |
|---|---|
| `src/main.rs` | Options and startup. Takes the port before the slow model load |
| `src/engine.rs` | The engine thread: loading, history reuse, images, MTP, sampling |
| `src/api.rs` | HTTP, OpenAI formats, images out of messages, shortening old thinking |
| `src/output.rs` | Streaming parser for thinking and `<tool_call>` blocks; stop strings |
| `src/template.rs` | Renders the chat template stored in the GGUF with minijinja |

One thread owns the model. HTTP handlers send it a `Job` and receive `Event`s over a channel.
A closed channel (client gone, or a stop string hit) stops generation.

## How it works

### Fitting the model on the GPU

`load` keeps the expert weights of the first `--cpu-moe` layers in RAM with a tensor buffer
override. It then creates the contexts and checks the free GPU memory. If loading fails or less
than 1.75 GiB is free (384 MiB without MTP), it moves 2 more layers to RAM and tries again.

The headroom matters: CUDA and the predictor allocate more once work starts, and llama.cpp
aborts the process when that fails.

### Reusing history

The engine keeps the tokens it has processed. It saves the recurrent state ("checkpoints", up to
12) where the last 3 messages of a prompt begin. For a new request it finds the common prefix,
restores the newest checkpoint inside it, cuts the attention cache there and reads the rest. With
no usable checkpoint it starts over.

### MTP speculative decoding

The draft context has its own memory. It must be rewound after guessing, before it sees the same
positions again, and both contexts must be cut back after rejected guesses. Getting this wrong
gives "inconsistent sequence positions" decode errors.

### Images

- `api.rs` swaps each image for a unique placeholder, renders the template and cuts the prompt
  there.
- The engine stores one entry per position. An image's entries are negative numbers made from a
  hash of its bytes, so prefix matching also compares images.
- The MTP predictor cannot read images. It gets one padding token per image position, one decode
  at a time, so its positions have no gap and it never reads past the target's output.
- Context use and `prompt_tokens` count cache cells, not positions.
- The projector runs on the CPU. Images are limited to 1024 tokens.
- An unreadable image becomes a short note, so it cannot block the conversation for good.

### Saving context

The chat template keeps all earlier thinking. In one long OpenCode session that was about a third
of everything sent to the model. The server keeps only the last `--old-thinking` characters of
each earlier thought. This is deterministic, so the cache stays usable: only the newest assistant
message is read again, from its checkpoint.

## Measurements

All on the machine above.

| Test | Result |
|---|---|
| `--kv f16` to `q8` (three 900-token answers) | 100, 109, 86 became 113, 120, 94 tok/s; 30 became 26 layers in RAM |
| MTP on or off, same 24 layers in RAM | 115 or 75 tok/s |
| `--mtp 3` instead of 2 | no better |
| 121k-token prompt, q8 | read at 1,179 tok/s, follow-up 1.1 s, at least 1.3 GB GPU memory free |
| 256k context, f16, 38 layers in RAM | about 82 tok/s with a 130k prompt |
| Accuracy at temperature 0 | same answers with and without MTP, and after rewinding (checked with f16) |

The saving from shortening old thinking is estimated from session data (about a quarter of the
context) and has not been measured in a long session.

## Things that went wrong before

- **llama.cpp from crates.io** (`llama-cpp-2` 0.1.161) fails with "unknown pre-tokenizer type:
  'qwen4'". `Cargo.toml` pins a git commit.
- **The PC froze and rebooted** during a 256k long-prompt test. Nothing was logged, so the cause
  is unproven; too little free GPU memory is the likely one. The headroom was raised after that.
  Run long tests under a memory limit (`systemd-run --user --scope -p MemoryMax=22G`) while
  watching `nvidia-smi`.
- **CUDA out-of-memory aborts** and **decode failures after MTP** led to the headroom and rewind
  rules above.

## Testing

`cargo test --release` covers the output parser, JSON formatting, thinking shortening and prompt
splitting. The end-to-end checks (tool calls, streaming, overflow, stop strings, history reuse,
images, an OpenCode run) were done by hand; their scripts are not in this repository.

## Ideas not built

- Keep two or three conversations cached, so agents that take turns do not read their history
  again. This is the biggest remaining wait: up to about 100 seconds in real use.
- Answer requests at the same time (they would share the 128k context).
- Image creation would need a separate model.
- Try the image projector on the GPU (`--mmproj-gpu` has not been tested).
