# Edits that cannot miss: substring constraint for `oldString`

> **Status: prototype, opt-in per request.** Nothing changes unless a client sends
> `moeshift.substring_constraint`. Verified with unit tests (suffix automaton, XML and
> JSON argument decoding, masking over the real Qwen3.5 vocabulary) and end to end on a
> Linux CPU build with a tiny random-weight model. Not yet run with a trained model or on
> a Mac; see [what remains](#what-remains).

## Problem

A coding agent edits a file by sending `oldString` and `newString`. When `oldString`
is not an exact substring of the file (wrong indentation, a misremembered identifier,
a line that changed since it was read) the edit fails and the agent needs another
round trip: the error goes back into the prompt, gets prefilled and the model writes
the call again. Locally that is 30–200 tok/s of prefill plus the regenerated call.

Hosted models cannot prevent this because the harness does not control decoding.
MoEShift does: while the model writes `oldString`, the sampler can allow only tokens
that keep the text a substring of the file.

## How tool calls are generated today

1. The router (`server-les-router.cpp`, `server-models.cpp`) proxies the request body
   unchanged to the worker of the requested model.
2. The worker renders the chat template (`oaicompat_chat_params_parse` in
   `server-common.cpp` → `common_chat_templates_apply`) and copies every other request
   field into the task parameters, so a vendor field reaches
   `server_task::params_from_json_cmpl` (`server-task.cpp`) untouched.
3. Tool-call formats of the wizard models:
   - **Qwen3.6 (`qwen35moe`) and Qwen3.5-style templates** use XML parameters:
     `<tool_call>\n<function=edit>\n<parameter=filePath>\n…\n</parameter>\n<parameter=oldString>\n…\n</parameter>…`.
     The autoparser (`chat-auto-parser-generator.cpp`) builds a PEG parser and a
     **lazy grammar** triggered by the tool-call marker when `tool_choice` is `auto`.
     Required arguments are generated in schema order, so `filePath` precedes
     `oldString` for OpenCode's edit tool. String values are parsed with one leading and
     one trailing whitespace character removed (`chat-peg-parser.cpp`).
   - **Inkling 2 Mini** (`common_chat_params_init_inkling2`) writes JSON:
     `<|content_invoke_tool_json|>{"name": "edit", "args": {"filePath": "…", "oldString": "…"}}`.
     It has a grammar only for `tool_choice: required` or a response format.
   - Qwen 3.8 Flash Next uses its GGUF's chat template; the constraint recognises both
     argument encodings above, so it does not depend on which one that template uses.
4. Sampling goes through `common_sampler` (`common/sampling.cpp`): reasoning budget,
   grammar, then the sampler chain. The grammar uses rejection sampling: the sampled
   token is checked alone and the full candidate list is masked only when it fails.

A GBNF grammar for "any substring of this file" would be a union over all suffixes and
far too slow in the grammar engine. A suffix automaton recognises exactly the substrings
of a text, is built in linear time and advances one byte with a short edge scan.

## Design

`common/substring-constraint.{h,cpp}` adds a `llama_sampler` that sits next to the
grammar in `common_sampler`:

- **Scanning.** Generated text outside reasoning blocks is scanned for a call opener
  (`<function=`, `<tool_call>` or `"name"`), then for the path argument
  (`<parameter=filePath>…</parameter>` or `"filePath": "…"`), then for the text argument
  (`<parameter=oldString>` or `"oldString": "`). A new call forgets the previous path.
  If the path has no contents in the request, or the text argument comes first, the
  value is left unconstrained.
- **Index.** The matching file is indexed with a suffix automaton over its bytes on
  first use (built once per request and file).
- **Value matcher.** For XML values, a small set of hypotheses tracks whether the last
  bytes are file text, the one trailing whitespace character the parser drops, or a
  prefix of `</parameter>`; one leading whitespace character is dropped as well. For
  JSON values, escapes are decoded (`\" \\ \/ \b \f \n \r \t \uXXXX` and surrogate pairs)
  and the unescaped quote ends the value. A partial `\u` escape is allowed only if some
  completion still decodes to a character that can follow, so the model cannot write
  itself into a dead end. Tokens are checked byte by byte, so tokens that straddle the
  value boundary (`b\n</par`, `x", "newString`) work; bytes after the end of the value
  are not constrained.
- **Completing token.** When the scanned text ends in a partial argument name of a known
  file, a token such as `>\n\n\n` or ` "foo` can complete the name and already carry
  value bytes. Candidates are then checked against a fresh value as well.
- **Sampling.** Like the grammar: the sampled token is checked first; only if it is
  rejected is every candidate masked and the token resampled. Candidates are first
  filtered by their first byte. If no candidate is allowed (only possible when another
  constraint conflicts), the sampler logs a warning and leaves the rest of that value
  unconstrained instead of stalling the request.
- **Not constrained:** text inside reasoning blocks, other arguments, other calls.

Exact substring is stricter than what OpenCode's edit tool accepts (it also tries
whitespace- and indentation-tolerant matches), so a constrained `oldString` always
takes the exact-match path. The constraint does **not** enforce uniqueness: an
`oldString` that occurs several times still fails without `replaceAll`. Enforcing
uniqueness at the closing tag is possible (occurrence counts per automaton state) but
`replaceAll` is generated after `oldString`, so the server cannot know whether several
matches are intended.

## Protocol

The client adds a `moeshift` object to `/v1/chat/completions` (or `/v1/completions`):

```json
{
  "model": "qwen-3.6-35b-a3b-q6-xl",
  "messages": [ ... ],
  "tools": [ ... ],
  "moeshift": {
    "substring_constraint": {
      "path_argument": "filePath",
      "text_argument": "oldString",
      "files": {
        "/Users/me/project/src/app.ts": "import { readFile } from ...\n",
        "/Users/me/project/README.md": "# Project\n"
      }
    }
  }
}
```

- `path_argument` and `text_argument` name the tool arguments. Any tool with both
  arguments is constrained (OpenCode's `edit`, and each `oldString` of a multi-edit call
  with a top-level `filePath`).
- `files` maps paths to their **current** contents, exactly as the edit tool will
  compare them. A generated path matches a key exactly; a relative path also matches the
  one key ending in `/<path>` (`./` is ignored). Ambiguous or unknown paths are not
  constrained.
- Files over 1 MiB are skipped with a warning (the index takes about 40–60 bytes per
  file byte while it is used). Invalid fields return HTTP 400.

**Why the client sends the contents.** The server must not read the filesystem (it
serves localhost requests and has no notion of the project root or of unsaved
buffers). The model picks the path during generation, so the client sends every file it
could edit. OpenCode's edit tool only edits files that were read in the session, so
"files read in this session, re-read from disk" is the natural set.

**Cost.** The contents are not part of the prompt, so there is no prefill cost and no
KV use. The request grows by the size of the files, sent over localhost and parsed once
(milliseconds for a few hundred KB). With prompt caching the prompt is unchanged, so the
field does not affect cache reuse.

## Measurements (Linux x86 CPU container, not a Mac)

`tests/test-substring-constraint.cpp` with `models/ggml-vocab-qwen35.gguf`
(248,320 tokens) and a 28 KB file:

| Step | Time |
|---|---:|
| Index build, 28 KB file | 0.56 ms |
| Token text table, once per request on first use | ~25 ms |
| Full masking of all candidates, per step while inside `oldString` | 1.6–2.5 ms |
| Steps where the sampled token is allowed | one token check |

Decode on the presets is ~70–80 ms per token, so full masking would add at most a few
percent while `oldString` is written and nothing elsewhere. These numbers are from a
different CPU and have not been measured on Apple Silicon.

## Tests

- `test-substring-constraint` (CTest, takes the Qwen3.5 vocab): automaton against brute
  force, XML trimming and closing-tag rules, JSON escapes and surrogate pairs, path
  resolution, unknown files and argument order, multi-edit, the completing-token case,
  and a simulated decode over the full vocabulary where the "model" prefers a wrong
  `oldString` (the result must close and be a substring).
- End to end (not committed: needs a model file). A Linux CPU build served a 2-layer
  random-weight Qwen2-vocabulary model; a grammar forced the tool-call prefix and the
  model wrote the value. With the constraint 20 of 20 values (XML and JSON) were
  substrings of the file and closed; without it the value was random text. Malformed
  `moeshift` fields returned 400 on both completion endpoints.
- Regression: `test-sampling`, `test-reasoning-budget`, `test-grammar-integration`,
  `test-llama-grammar` pass.

## What remains

1. **Harness (shiftcode).** Gate on the MoEShift provider (release builds through
   `App.shiftcodeDefaults`). Before each request, collect the files read in the session
   (OpenCode tracks them for its read-before-edit check), re-read them from disk, cap
   the total (e.g. the 8 most recent files, 2 MiB), apply the edit tool's own
   normalisation (e.g. line endings) and pass the object as an extra body field of the
   OpenAI-compatible provider. Everything else stays unchanged.
2. **Mac validation** with Qwen3.6, Qwen 3.8 Flash Next and Inkling 2 Mini in OpenCode:
   failed-edit rate with and without the constraint, per-token sampling time while
   active, and confirmation that Flash Next's template uses one of the two encodings.
3. Possible follow-ups, only with data: cache the token text table per model instead of
   per request; uniqueness at the closing tag when the client opts in; other call
   encodings (e.g. gpt-oss channels) if a supported model needs them.
