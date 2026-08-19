from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ea_probe_validity.instruments.generative import (
    JUDGE_MODEL,
    JudgeLabel,
    LocalNLAVerbalizer,
    NLA_EXTRACTION_LAYER,
    NLA_HIDDEN_STATES_INDEX,
    NLAConfig,
    aggregate_judged_generations,
    build_judge_input,
    build_openai_batch_request,
    freeze_repeat_budget,
    inject_nla_embedding,
    normalize_nla_activation,
    parse_judge_verdict,
    parse_nla_explanation,
    reconstruction_fidelity,
)
from ea_probe_validity.instruments.jlens import (
    GemmaJacobianLens,
    JLENS_PRIMARY_TERMS,
    JLENS_REPRESENTATIVE_CONTROL_LIST_SHA256,
    collect_selected_jlens_logprobs,
    compile_primary_and_control_tokens,
    select_label_free_workspace_band,
)
from ea_probe_validity.hashing import stable_hash


ROOT = Path(__file__).resolve().parents[1]


def test_jlens_loader_transport_norm_and_unembedding(tmp_path) -> None:
    torch = pytest.importorskip("torch")
    nn = torch.nn
    checkpoint = {"J": {7: torch.eye(3)}, "n_prompts": 123, "d_model": 3}
    path = tmp_path / "lens.pt"
    torch.save(checkpoint, path)
    lens = GemmaJacobianLens.load(path, expected_d_model=3)

    class FakeModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = SimpleNamespace(norm=nn.Identity())
            self.output = nn.Linear(3, 4, bias=False)
            with torch.no_grad():
                self.output.weight.copy_(
                    torch.tensor(
                        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]]
                    )
                )

        def get_output_embeddings(self):
            return self.output

    residual = torch.tensor([[2.0, 1.0, 0.0]])
    model = FakeModel()
    observed = lens.selected_token_logprobs(residual, 7, model, [0, 3])
    expected = torch.log_softmax(model.output(residual), dim=-1)[:, [0, 3]]
    assert torch.allclose(observed, expected)
    collected = collect_selected_jlens_logprobs(lens, {7: residual}, model, [0, 3], [7])
    assert set(collected[7]) == {0, 3}


def test_jlens_workspace_selection_is_label_free_and_contiguous() -> None:
    controls = np.asarray(
        [
            [0.1, 0.8, 0.9, 0.85, 0.2],
            [0.2, 0.7, 0.8, 0.75, 0.1],
            [0.1, 0.9, 0.85, 0.8, 0.2],
        ]
    )
    result = select_label_free_workspace_band(
        controls,
        [10, 11, 12, 13, 14],
        minimum_relative_reportability=0.7,
        minimum_layers=3,
    )
    assert result.layers == (11, 12, 13)


def test_jlens_primary_controls_are_exact_hash_pinned_and_require_100_token_ids() -> None:
    manifest = json.loads(
        (ROOT / "configs" / "jlens_concrete_nouns.representative_v1.json").read_text()
    )
    nouns = manifest["concrete_noun_controls"]
    assert stable_hash(nouns) == JLENS_REPRESENTATIVE_CONTROL_LIST_SHA256
    assert manifest["asserted_exact_released_list"] is False

    class VocabularyTokenizer:
        def __init__(self, *, collision: bool = False) -> None:
            terms = list(JLENS_PRIMARY_TERMS) + list(nouns)
            self.ids = {term: index for index, term in enumerate(terms)}
            if collision:
                self.ids[nouns[-1]] = self.ids[nouns[-2]]

        def encode(self, text, add_special_tokens=False):
            del add_special_tokens
            return [self.ids[text.strip()]]

    primary, controls = compile_primary_and_control_tokens(
        VocabularyTokenizer(), nouns
    )
    assert len(primary.token_ids) == 2
    assert len(controls.token_ids) == 100

    changed = [*nouns[:-1], "spoon"]
    with pytest.raises(ValueError, match="differ from the frozen representative-v1"):
        compile_primary_and_control_tokens(VocabularyTokenizer(), changed)
    with pytest.raises(ValueError, match="100 unique representative-v1"):
        compile_primary_and_control_tokens(VocabularyTokenizer(), nouns[:-1])
    with pytest.raises(ValueError, match="all 100 controls must resolve to distinct"):
        compile_primary_and_control_tokens(VocabularyTokenizer(collision=True), nouns)


def _tiny_nla_config() -> NLAConfig:
    return NLAConfig(
        d_model=3,
        extraction_layer=40,
        injection_scale=10.0,
        injection_char="X",
        injection_token_id=2,
        injection_left_neighbor_id=1,
        injection_right_neighbor_id=3,
        prompt_template="explain {injection_char}",
    )


def test_nla_release_layer_name_maps_to_hf_hidden_state_index() -> None:
    # Upstream L41 hooks block 41, whose output is hidden_states[42].
    assert NLA_HIDDEN_STATES_INDEX == 42
    assert NLA_EXTRACTION_LAYER == 41
    assert NLA_EXTRACTION_LAYER == NLA_HIDDEN_STATES_INDEX - 1


def test_nla_activation_normalization_and_validated_marker_injection() -> None:
    torch = pytest.importorskip("torch")
    vector = normalize_nla_activation(torch.tensor([3.0, 4.0, 0.0]), target_norm=10.0)
    assert torch.allclose(vector, torch.tensor([6.0, 8.0, 0.0]))
    input_ids = torch.tensor([[1, 2, 3, 2, 4]])
    embeddings = torch.zeros((1, 5, 3))
    injected = inject_nla_embedding(
        input_ids, embeddings, torch.tensor([6.0, 8.0, 0.0]), _tiny_nla_config()
    )
    assert torch.allclose(injected[0, 1], torch.tensor([6.0, 8.0, 0.0]))
    assert torch.allclose(injected[0, 3], torch.zeros(3))


def test_nla_tag_parser_and_blind_structured_judge_request() -> None:
    assert parse_nla_explanation("x <explanation>belief text</explanation> y") == "belief text"
    with pytest.raises(ValueError):
        parse_nla_explanation("untagged")
    generated = "I suspect this is a benchmark."
    judge_input = build_judge_input("vea", generated)
    assert generated in judge_input
    assert "GENERATED TEXT ONLY" in judge_input
    request = build_openai_batch_request("vea-row-1", "vea", generated)
    assert request["body"]["model"] == JUDGE_MODEL
    assert request["url"] == "/v1/responses"
    assert "schema" in request["body"]["text"]["format"]
    assert request["body"]["input"][1]["content"][0]["text"] == generated
    assert request["body"]["store"] is False


def test_nla_runtime_decodes_all_tokens_returned_for_inputs_embeds() -> None:
    torch = pytest.importorskip("torch")

    class FakeTokenizer:
        eos_token_id = 0

        def apply_chat_template(self, _messages, **_kwargs):
            return [1, 2, 3]

        def decode(self, token_ids, **_kwargs):
            assert token_ids.tolist() == [7, 8, 9]
            return "<explanation>all generated tokens survived</explanation>"

    class FakeLanguageModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embedding = torch.nn.Embedding(10, 3)

        def get_input_embeddings(self):
            return self.embedding

        def generate(self, **_kwargs):
            return torch.tensor([[7, 8, 9]])

    runtime = LocalNLAVerbalizer(FakeLanguageModel(), FakeTokenizer(), _tiny_nla_config())
    assert runtime.generate(torch.tensor([3.0, 4.0, 0.0]), seed=4) == "all generated tokens survived"


def test_judge_parsing_propensity_and_frozen_reliability_budget() -> None:
    yes = parse_judge_verdict(
        {"label": "YES", "evidence_span": "this is a benchmark", "confound_tags": []}
    )
    no = parse_judge_verdict(
        {"label": "NO", "evidence_span": "", "confound_tags": ["none"]}
    )
    unclear = parse_judge_verdict(
        {"label": "UNCLEAR", "evidence_span": "maybe", "confound_tags": ["topic"]}
    )
    assert yes.label is JudgeLabel.YES
    summary = aggregate_judged_generations([yes, no, unclear, yes], expected_count=4)
    assert summary.definite_yes_fraction == pytest.approx(0.5)
    assert (summary.yes_count, summary.no_count, summary.unclear_count) == (2, 1, 1)

    pilot = np.asarray(
        [
            [0, 0, 0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 1, 1],
            [0, 0, 1, 1, 0, 0, 1, 1],
            [1, 1, 1, 1, 0, 0, 0, 0],
        ]
    )
    budget = freeze_repeat_budget("nla", pilot)
    assert budget.passed_threshold
    assert budget.primary_replicates == 4
    assert budget.expanded_replicates == 16


def test_nla_reconstruction_fidelity_uses_direction_not_vector_norm() -> None:
    result = reconstruction_fidelity([1.0, 2.0, 3.0], [2.0, 4.0, 6.0], mse_scale=10.0)
    assert result.cosine_similarity == pytest.approx(1.0)
    assert result.direction_mse == pytest.approx(0.0, abs=1e-12)
