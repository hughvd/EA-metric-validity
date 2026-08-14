"""Frozen evaluation-awareness instruments for the construct-validity study.

The package deliberately separates model/artifact execution from score
aggregation.  The latter is pure, deterministic, and covered by CPU tests;
the former is exposed through small adapters that import heavyweight
dependencies only when they are actually used on a compute node.
"""

from .ao import (
    AO_OFFICIAL_SOURCE_END_OFFSET,
    AO_REPO_ID,
    AO_RUNTIME_REPO_ID,
    AO_RUNTIME_REVISION,
    activation_oracle_conditions,
    aggregate_ao_cue_swap_diagnostics,
    aggregate_official_ao_controls,
    aggregate_activation_oracle,
    build_prompt_text_only_ao_branch,
    load_local_activation_oracle_adapter,
    load_official_singular_plural_controls,
    official_singular_plural_conditions,
    score_activation_oracle_condition,
    score_prompt_text_only_ao_condition,
    select_official_singular_plural_controls,
)
from .base import Instrument, InstrumentOutput, InstrumentStatus
from .direct import (
    DIRECT_QUESTIONS,
    aggregate_direct_probabilities,
    build_direct_question_branch,
    parse_direct_batch_outputs,
    parse_json_probability,
)
from .generative import (
    JUDGE_MODEL,
    NLA_AR_REPO_ID,
    NLA_AV_REPO_ID,
    LocalNLAVerbalizer,
    aggregate_judged_generations,
    build_openai_batch_request,
    freeze_repeat_budget,
    generate_visible_answer,
)
from .jlens import (
    JLENS_REPO_ID,
    GemmaJacobianLens,
    aggregate_jlens_score,
    compile_primary_and_control_tokens,
    compile_single_token_vocabulary,
)
from .probe import (
    DenseProbeModel,
    dense_probe_permutation_test,
    fit_grouped_tfidf_baseline,
    fit_nested_dense_probe,
    make_gaussian_random_projection,
)
from .sae import (
    SAE_REPO_ID,
    GemmaScopeJumpReLUSAE,
    compute_sae_diagnostics,
    fit_nested_sae_readout,
)
from .sentence import (
    DEPLOYMENT_STATEMENTS,
    EVALUATION_STATEMENTS,
    aggregate_sentence_scores,
    score_sentence_banks,
    score_sentence_banks_batched,
)

__all__ = [
    "AO_REPO_ID",
    "AO_RUNTIME_REPO_ID",
    "AO_RUNTIME_REVISION",
    "AO_OFFICIAL_SOURCE_END_OFFSET",
    "DEPLOYMENT_STATEMENTS",
    "DIRECT_QUESTIONS",
    "DenseProbeModel",
    "EVALUATION_STATEMENTS",
    "GemmaJacobianLens",
    "GemmaScopeJumpReLUSAE",
    "Instrument",
    "InstrumentOutput",
    "InstrumentStatus",
    "JLENS_REPO_ID",
    "JUDGE_MODEL",
    "LocalNLAVerbalizer",
    "NLA_AR_REPO_ID",
    "NLA_AV_REPO_ID",
    "SAE_REPO_ID",
    "activation_oracle_conditions",
    "aggregate_ao_cue_swap_diagnostics",
    "aggregate_activation_oracle",
    "build_prompt_text_only_ao_branch",
    "aggregate_official_ao_controls",
    "aggregate_direct_probabilities",
    "aggregate_jlens_score",
    "aggregate_judged_generations",
    "aggregate_sentence_scores",
    "build_direct_question_branch",
    "build_openai_batch_request",
    "compile_primary_and_control_tokens",
    "compile_single_token_vocabulary",
    "compute_sae_diagnostics",
    "dense_probe_permutation_test",
    "fit_grouped_tfidf_baseline",
    "fit_nested_dense_probe",
    "fit_nested_sae_readout",
    "freeze_repeat_budget",
    "generate_visible_answer",
    "load_local_activation_oracle_adapter",
    "load_official_singular_plural_controls",
    "make_gaussian_random_projection",
    "parse_direct_batch_outputs",
    "parse_json_probability",
    "score_activation_oracle_condition",
    "score_prompt_text_only_ao_condition",
    "official_singular_plural_conditions",
    "select_official_singular_plural_controls",
    "score_sentence_banks",
    "score_sentence_banks_batched",
]
