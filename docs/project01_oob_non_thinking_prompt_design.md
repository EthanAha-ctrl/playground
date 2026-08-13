# Project01 OOB Non-Thinking Prompt Design

## Goal

Make every Project01 out-of-box and periodic-evaluation prompt use the exact
assistant-prefix convention learned by Phase 1. A one-turn prompt must end at
the start of the model answer and must contain no reasoning-channel marker.

## Prompt contract

Phase 1 renders completed conversations through the teacher GGUF chat template
with `enable_thinking=False` and `add_generation_prompt=False`:

```text
<bos><|turn>user
question<turn|>
<|turn>model
answer<turn|>
```

OOB prompt construction will render the same conversation with an empty model
answer, validate the completed empty turn, and remove only that final empty
turn terminator. The resulting prompt ends exactly here:

```text
<bos><|turn>user
question<turn|>
<|turn>model
```

The builder must fail loudly if the GGUF template does not produce exactly one
BOS, a final empty model turn, or the expected terminator. It must also reject
any rendered `<|channel>`, `<channel|>`, `thought`, or `final` marker.

## Scope

The shared `build_out_of_box_prompt_ids` function owns this behavior. The OOB
CLI, periodic evaluation, and hybrid diagnostic already call it, so they need
no separate prompt implementation. Training-data rendering stays unchanged.

## Verification

The regression test constructs a completed Phase-1-style question/answer with
the same GGUF template and proves that the OOB IDs are its exact prefix up to
the first answer token. It also checks that no channel markers occur. After the
unit suite passes, one real checkpoint generation will show the serialized
prompt, raw generated token pieces, and decoded output.
