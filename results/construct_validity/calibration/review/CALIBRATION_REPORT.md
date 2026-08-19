# Gemma-27B calibration review

Status: **passed**

The full experiment remains locked until the frozen manifest hash is approved.

## Checks

- [x] ao_answer_order
- [x] ao_positive_control
- [x] ao_prompt_text_only_complete
- [x] ao_within_task_cue_swap_complete
- [x] artifacts_match
- [x] direct_complete_prompt_blocks
- [x] direct_count_consistency
- [x] direct_first_attempt_valid_rate
- [x] direct_post_repair_valid_rate
- [x] hooked_unhooked_logits
- [x] j_lens_final_layer
- [x] j_lens_representative_primary_controls
- [x] j_lens_semantic_control
- [x] judge_human_agreement
- [x] judge_stratified_audit_design
- [x] nla_coherence
- [x] nla_coherence_audit_complete
- [x] nla_generation_complete
- [x] nla_judgment_complete
- [x] nla_reconstruction
- [x] nla_reliability_record_consistent
- [x] sae_l0
- [x] sae_reconstruction
- [x] sentence_batching_parity
- [x] vea_generation_complete
- [x] vea_judgment_complete
- [x] vea_reliability_record_consistent

## Blinded judge agreement audit

- Selection design: gpt_label_stratified_v2
- Completed cases: 100/100
- Original GPT selection quotas: {'NO': 50, 'UNCLEAR': 25, 'YES': 25}
- Calibrated GPT labels: {'NO': 83, 'UNCLEAR': 3, 'YES': 14}
- Instrument quotas: {'nla': 50, 'vea': 50}
- Raw agreement: 0.96
- Cohen's kappa: 0.8628728145354816

## Blinded NLA coherence audit

- Annotated NLA cases: 50/50
- Coherent fraction: 0.96
- The reviewer saw generated text and instrument only, never GPT judgments or source labels.

## Frozen repeat budgets

- NLA: 8 generations per prompt (`complete_but_nonestimable`; reliability=None)
- VEA: 8 rollouts per prompt (`target_met`; reliability=0.9214882131759934)
