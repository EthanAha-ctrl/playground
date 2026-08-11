# Project01 Pre-Final-Norm Tape-Out Design

Project01 hidden distillation aligns transformer-block outputs before the model-wide final
RMSNorm. Teacher semantic layer 30 is `l_out-29`; student semantic layer 15 is the output of its
second teacher-faithful tail block. Both tensors participate in hidden MSE/cosine loss.

The post-final-RMSNorm feature remains a separate runtime value named `final_hidden`. It does not
participate in hidden distillation. The student copies GGUF `output_norm.weight[2816]` exactly in
BF16 and freezes it. Gemma applies the vocabulary projection to this normalized feature during
inference. Periodic entropy and top-1 metrics must likewise use post-final-RMSNorm teacher and
student features.

The Project01 wrapper captures both teacher tensors without modifying llama.cpp: `l_out-29` is
mapped to teacher layer 30, while `h_nextn` is captured through a private final-hidden capture ID.
Public layer requests remain restricted to layers 1 through 30. Missing or ambiguous capture data
is fatal; there is no fallback.

The currently stopped training run is invalid for this objective. The replacement Phase 1 run
starts at token zero with random model initialization, new AdamW state, and a new LR schedule.
