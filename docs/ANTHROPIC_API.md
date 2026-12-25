# Anthropic-compatible API

`cascadia run` and `cascadia worker --api` also serve the Anthropic Messages API, on the same port and the same engine as the OpenAI-compatible API. An Anthropic client works once its base URL and model name point here.

| Route | What it does |
|---|---|
| `POST /v1/messages` | One reply, whole or streamed (`"stream": true`) |
| `POST /v1/messages/count_tokens` | The prompt's token count, from the model's own tokenizer and chat template |
| `GET /v1/models`, `GET /v1/models/{id}` | Models in Anthropic's shape, when the request carries `anthropic-version`. Without that header `GET /v1/models` is the OpenAI list, unchanged |

Batches, Files and Anthropic's hosted tools (web search, code execution) are refused, never faked.

## Quick start

```bash
cascadia run ./Qwen3-4B-int4-ov --engine ov-genai --device GPU --api 127.0.0.1:8000
```

The base URL has no `/v1`. Cascadia does not check the API key, but the SDKs need one to start, so any text will do.

```python
import anthropic

client = anthropic.Anthropic(base_url="http://127.0.0.1:8000", api_key="none")
message = client.messages.create(
    model="Qwen3-4B-int4-ov",
    max_tokens=256,
    messages=[{"role": "user", "content": "Capital of France?"}],
)
print(message.content[0].text)
```

```ts
import Anthropic from "@anthropic-ai/sdk";

const client = new Anthropic({ baseURL: "http://127.0.0.1:8000", apiKey: "none" });
const stream = client.messages.stream({
  model: "Qwen3-4B-int4-ov",
  max_tokens: 256,
  messages: [{ role: "user", content: "Capital of France?" }],
});
stream.on("text", (text) => process.stdout.write(text));
await stream.finalMessage();
```

## Claude Code

Claude Code sends about 12,000 tokens of instructions and tools before your first word, and assumes a window of 1M tokens for a model it does not know. Tell it the real window, or it will not compact in time.

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8000
export ANTHROPIC_AUTH_TOKEN=none
export ANTHROPIC_MODEL=Qwen3-4B-int4-ov
export ANTHROPIC_DEFAULT_HAIKU_MODEL=$ANTHROPIC_MODEL   # background work
export CLAUDE_CODE_MAX_CONTEXT_TOKENS=40960             # max_input_tokens from GET /v1/models/{id}
export CLAUDE_CODE_MAX_OUTPUT_TOKENS=8192               # leave room for the prompt
claude
```

Claude Code repeats its whole history, tool screenshots included, on every request. These routes take bodies up to 32 MB for that (32 times `--api-max-body-mb`, 32 MB at most, unless the flag itself is higher). The text in them, images left out, is held to `--api-max-body-mb`, 1 MB by default: raise that if the model's window is over about 200,000 tokens.

Use a model that calls tools well and a window of at least 32k. When a prompt no longer fits, the reply is `prompt is too long: N tokens > M maximum`, which Claude Code answers by compacting the conversation.

## Model names

`model` is the name `GET /v1/models` lists. An unknown name is a 404. A client that insists on its own names can be given an alias, which is off by default:

```bash
cascadia run … --model-alias claude-sonnet-5-6
```

The reply always names the model that answered.

## What each engine supports

| | ov-genai | ov-runtime | ov-dist-spec | gemma4 | qwen35 | sparse-moe | sycl-llama |
|---|---|---|---|---|---|---|---|
| Text, system prompts, tools, stop sequences, token counts | yes | yes | yes | yes | yes | yes | yes |
| `temperature`, `top_p`, `top_k` | yes | greedy only | greedy only | greedy only | greedy only | yes | yes |
| `tool_choice` `any`, `tool` | refused | refused | refused | refused | refused | refused | yes, see below |
| `thinking` blocks | yes | yes | yes | yes | yes | yes | accepted, no blocks |
| `cache_read_input_tokens` | no | no | no | no | yes | no | yes |
| Images, PDFs, `output_config.format` | refused | refused | refused | refused | refused | refused | refused |

Thinking blocks also need a model whose chat template marks its reasoning with `<think>`: Qwen, DeepSeek and GLM do, Gemma 4 does not. Gemma 4's own tool-call format is not read on `ov-genai` (nor on the OpenAI API), so its calls arrive as text there. Greedy-only engines accept the sampling fields and ignore them, as they do on the OpenAI API. The `mock` engine has no chat template, so it takes a single user message.

## Behaviour worth knowing

- **Versions.** `anthropic-version: 2023-06-01` (also the default) accepts `temperature`, `top_p` and `top_k`; `2026-10-21` refuses them, as Anthropic does. Any `anthropic-beta` value is accepted.
- **Thinking** is off unless asked for. `adaptive` and `enabled` turn on the model's own reasoning, and its text comes back unshortened unless `display` is `"omitted"`. `budget_tokens` is not enforced; `max_tokens` bounds reasoning and answer together. The `signature` is the constant `cascadia-unsigned`: it signs nothing and is never checked. `output_config.effort` reaches the model only with thinking on and a chat template that takes that level, and never on `sycl-llama`; elsewhere it changes nothing. A model that answers without closing the reasoning block its template opened has that text in both blocks.
- **Unknown fields** are refused by name (`<field>: Extra inputs are not permitted`) rather than ignored. `cache_control`, `metadata`, `service_tier` and the `clear_thinking_20251015` edit of `context_management` are accepted and change nothing.
- **Prefill** is refused: the last message must be the user's.
- **Prefix caching** is the engine's own. With `display: "omitted"` the client has no reasoning to send back, and a tool search (`tool_reference`) puts new tools at the head of the prompt; both make the next prompt be read again from the point where it changed.
- **`strict` tools** are accepted, but the arguments are not held to the schema. Validate them.
- **Tool arguments** a model writes as text (Qwen's `<parameter=…>` form, GLM's `<arg_value>`) are read as the number, boolean, list or object the tool's schema asks for. White space at the start and end of a value is kept, which file edits need; `/v1/chat/completions` trims it. Arguments that are no JSON at all arrive as `{}`, or in a stream as the model wrote them, which the SDKs report as an error.
- **Forced tool calls** need room in `max_tokens`: llama-server lets the model write text before the call, and a reply that stops with `max_tokens` can hold only that text.
- **Text after a tool call** in the same reply is left out, as on `/v1/chat/completions`.
- **`disable_parallel_tool_use`** keeps the first call and drops the rest.
- **Images** in the last user message are refused. One in an earlier message or a tool result is replaced by a sentence telling the model it cannot see it, so an agent's session goes on.
- **Streaming on `ov-genai`** sends the whole reply as one piece at the end, with pings until then. `cascadia worker --cb` streams it token by token.
- **Usage** arrives in the last `message_delta`; `message_start` is sent before the prompt is read and carries zero.
- **Safeguards** are refused by name. Cascadia never returns a `safeguard_results`.
