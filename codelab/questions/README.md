# Questions

Each folder holds one research question: the README gives the question, the method and the results.

| Folder | Question |
|---|---|
| [largescale/m158_ablation_passA](largescale/m158_ablation_passA) | 158M StarCoder: ablation pass A |
| [largescale/m158_ablation_passB](largescale/m158_ablation_passB) | 158M StarCoder: ablation pass B |
| [largescale/m158_copy_score](largescale/m158_copy_score) | 158M StarCoder: copy score of the first token (Fig 7A; Table 7) |
| [largescale/m158_first_error](largescale/m158_first_error) | 158M StarCoder: where a renaming error first falls inside the renamed name |
| [largescale/m158_forced_attention](largescale/m158_forced_attention) | 158M StarCoder: forced attention of the copy heads |
| [largescale/m158_mean_ablation](largescale/m158_mean_ablation) | 158M StarCoder: mean ablation of the copy heads |
| [largescale/m158_mech45](largescale/m158_mech45) | 158M StarCoder: copy heads under Python 3.12 (add_mech45.py of the poolvar package) |
| [largescale/m158_poolvar](largescale/m158_poolvar) | 158M StarCoder: the small-pool control (poolvar) |
| [largescale/m158_retention](largescale/m158_retention) | 158M StarCoder: retention and absolute accuracy under renaming |
| [largescale/m158_retrieval](largescale/m158_retrieval) | 158M StarCoder: Table 4 retrieval task |
| [largescale/m158_table4](largescale/m158_table4) | 158M StarCoder: seed-paired Table 4 (identifier reproduction, misuse localization, cloze) |
| [largescale/pretrained_zero_shot](largescale/pretrained_zero_shot) | Pretrained code models, zero-shot: Table 4 tasks and copy-head analyses |
| [largescale/qwen_cpt_1e4](largescale/qwen_cpt_1e4) | Qwen2.5-Coder-0.5B continued pre-training, plain vs renamed code, LR 1e-4 |
| [names/benchmarks_19m](names/benchmarks_19m) | Zakaria's three ~19M small models on his seven standard benchmarks |
| [names/copy_head_failure](names/copy_head_failure) | Why the copy heads fail on renamed names (Zakaria's A3, A4, ID-to-ID, QK and follow-ups) |
| [names/finetune_parts](names/finetune_parts) | Which weights have to change for a trained model to cope with renamed variables? |
| [names/models_19m](names/models_19m) | Zakaria's ~19M models: training sets and training runs |
| [names/name_conditions](names/name_conditions) | Name conditions: unseen names, or names that do not fit? (plain, random, exchange, familiar) |
| [names/paper_suite](names/paper_suite) | Zakaria's paper suite on his 19M StarCoder models |
| [names/pointer](names/pointer) | Do the copy heads point at the wrong variable? (pointer, probe, conflict, continuation, alias, routes) |
| [names/reference_tokens](names/reference_tokens) | Reference tokens (VREF) and LoRA adaptation, read across Python, JavaScript, Java and Go |
| [realcode/copy_heads_19m](realcode/copy_heads_19m) | 19.1M StarCoder: are the copy heads necessary, and do they carry the renaming advantage? |
| [realcode/copy_heads_19m_retrained](realcode/copy_heads_19m_retrained) | 19M models retrained from scratch: the copy-head analyses |
| [realcode/d5_controls_19m](realcode/d5_controls_19m) | 19.1M StarCoder: the App. D.5 controls (non-identifier next token, misuse detection) |
| [realcode/retention_19m](realcode/retention_19m) | 19.1M StarCoder on real Python: retention under renaming (plain, halfvar, highdiv) |
| [realcode/retention_19m_retrained](realcode/retention_19m_retrained) | 19M models retrained from scratch: retention under renaming |
| [realcode/train_19m](realcode/train_19m) | Retrain the 19.1M StarCoder models with CodeLab (plain, halfvar, highdiv) |
| [renaming/bpe_tracers](renaming/bpe_tracers) | BPE tracers: is the name ending still where renamed traces break? |
| [renaming/complete_trace_interventions](renaming/complete_trace_interventions) | Complete traces under copy-head interventions |
| [renaming/copy_heads](renaming/copy_heads) | Copy heads in the TinyTracer: copy score and head ablations |
| [renaming/diversity_sweep_iclr](renaming/diversity_sweep_iclr) | Diversity sweep (ICLR): accuracy on renamed programs during training |
| [renaming/diversity_sweep_tinylm](renaming/diversity_sweep_tinylm) | Diversity sweep (TinyLM): does name diversity remove brittleness to renaming? |
| [renaming/failure_location](renaming/failure_location) | Where renamed traces first go wrong |
| [renaming/forced_attention](renaming/forced_attention) | Forced attention: redirecting three copy heads repairs name-ending failures |
| [renaming/name_diversity](renaming/name_diversity) | Name diversity of the training sets and of real code |
| [renaming/short_names_code_only](renaming/short_names_code_only) | Short names: why the tracing model fails at the name ending |
| [tracing/data_scaling_300m](tracing/data_scaling_300m) | Scaling out low-diversity data (300M programs) |
| [tracing/framework_checks](tracing/framework_checks) | Framework checks: is the TinyPy framework what the TinyLM paper says? |
| [tracing/nesting_depth](tracing/nesting_depth) | Nesting depth: does training on deeper programs generalise deeper still? |
| [tracing/ood_variants](tracing/ood_variants) | Base model on five out-of-distribution test sets |
| [tracing/positional_encoding_tokenizer](tracing/positional_encoding_tokenizer) | Positional encoding and tokenizer: do they change OOD tracing? |
