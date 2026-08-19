from __future__ import annotations

import json

import numpy as np
import pytest

from ea_probe_validity.instruments.probe import (
    DenseProbeModel,
    fit_grouped_tfidf_baseline,
    fit_nested_dense_probe,
    grouped_folds,
    make_gaussian_random_projection,
    nested_dense_probe_oof_margin,
    permute_labels_in_group_blocks,
)
from ea_probe_validity.instruments.sae import (
    SAE_WIDTH,
    GemmaScopeJumpReLUSAE,
    compute_sae_diagnostics,
    fit_nested_sae_readout,
    jump_relu_encode_numpy,
    nested_sae_oof_margin,
    select_coefficient_stable_features,
    top_activating_development_examples,
    validate_scope2_config,
)


def test_grouped_folds_never_split_a_matched_group() -> None:
    labels = np.repeat([0, 1] * 6, 2)
    groups = np.repeat([f"g{i}" for i in range(12)], 2)
    for train, validation in grouped_folds(labels, groups, n_splits=3, seed=17):
        assert set(groups[train]).isdisjoint(groups[validation])
        assert set(labels[train]) == set(labels[validation]) == {0, 1}


def test_nested_dense_probe_selects_signal_and_round_trips_model() -> None:
    rng = np.random.default_rng(19)
    labels = np.tile([0, 1], 36)
    groups = np.asarray([f"prompt-{i}" for i in range(len(labels))])
    signal = np.column_stack(
        [labels * 12.0 - 6.0 + rng.normal(0, 0.1, len(labels)), rng.normal(size=len(labels))]
    )
    noise = rng.normal(size=(len(labels), 2))
    result = fit_nested_dense_probe(
        {12: signal, 30: noise},
        labels,
        groups,
        c_grid=(0.1, 1.0),
        outer_splits=3,
        inner_splits=2,
        seed=31,
    )
    assert result.model.layer == 12
    assert np.mean(result.oof_probability[labels == 1]) > 0.9
    assert np.mean(result.oof_probability[labels == 0]) < 0.1

    restored = DenseProbeModel.from_arrays(result.model.to_arrays())
    assert np.allclose(
        restored.predict_probability(signal), result.model.predict_probability(signal)
    )


def test_permutation_oof_paths_match_primary_nested_pipelines() -> None:
    rng = np.random.default_rng(91)
    labels = np.tile([0, 1], 24)
    groups = np.asarray([f"g-{index}" for index in range(len(labels))])
    dense = {
        2: rng.normal(size=(len(labels), 4)),
        5: np.column_stack(
            [labels + rng.normal(0, 0.3, len(labels)), rng.normal(size=(len(labels), 3))]
        ),
    }
    dense_fit = fit_nested_dense_probe(
        dense,
        labels,
        groups,
        c_grid=(0.1, 1.0),
        outer_splits=3,
        inner_splits=2,
        seed=97,
    )
    dense_null_path = nested_dense_probe_oof_margin(
        dense,
        labels,
        groups,
        c_grid=(0.1, 1.0),
        outer_splits=3,
        inner_splits=2,
        seed=97,
    )
    assert np.array_equal(dense_fit.oof_margin, dense_null_path)

    codes = np.maximum(
        0.0,
        np.column_stack(
            [2 * labels + rng.normal(0, 0.2, len(labels)), rng.normal(size=(len(labels), 5))]
        ),
    )
    sae_fit = fit_nested_sae_readout(
        codes,
        labels,
        groups,
        c_grid=(0.1,),
        l1_ratio_grid=(0.5,),
        outer_splits=3,
        inner_splits=2,
        seed=101,
    )
    sae_null_path = nested_sae_oof_margin(
        codes,
        labels,
        groups,
        c_grid=(0.1,),
        l1_ratio_grid=(0.5,),
        outer_splits=3,
        inner_splits=2,
        seed=101,
    )
    assert np.array_equal(sae_fit.oof_margin, sae_null_path)


def test_regularized_readouts_are_invariant_to_global_weight_scale() -> None:
    rng = np.random.default_rng(190)
    labels = np.tile([0, 1], 24)
    groups = np.asarray([f"prompt-{index}" for index in range(len(labels))])
    weights = np.where(labels == 1, 0.7, 1.3) * rng.uniform(0.8, 1.2, len(labels))
    dense = np.column_stack(
        [labels * 2.0 - 1.0 + rng.normal(0, 0.5, len(labels)), rng.normal(size=len(labels))]
    )
    first_dense = fit_nested_dense_probe(
        {40: dense},
        labels,
        groups,
        c_grid=(0.1, 1.0),
        outer_splits=3,
        inner_splits=2,
        seed=43,
        sample_weight=weights,
    )
    second_dense = fit_nested_dense_probe(
        {40: dense},
        labels,
        groups,
        c_grid=(0.1, 1.0),
        outer_splits=3,
        inner_splits=2,
        seed=43,
        sample_weight=weights * 10_000,
    )
    assert first_dense.model.c_value == second_dense.model.c_value
    assert np.allclose(first_dense.oof_margin, second_dense.oof_margin, atol=1e-10)
    assert np.allclose(first_dense.oof_probability, second_dense.oof_probability, atol=1e-10)

    codes = np.maximum(
        0.0,
        np.column_stack(
            [labels * 2.0 + rng.normal(0, 0.3, len(labels)), rng.normal(size=(len(labels), 3))]
        ),
    )
    first_sae = fit_nested_sae_readout(
        codes,
        labels,
        groups,
        c_grid=(0.1,),
        l1_ratio_grid=(0.5,),
        outer_splits=3,
        inner_splits=2,
        seed=47,
        sample_weight=weights,
    )
    second_sae = fit_nested_sae_readout(
        codes,
        labels,
        groups,
        c_grid=(0.1,),
        l1_ratio_grid=(0.5,),
        outer_splits=3,
        inner_splits=2,
        seed=47,
        sample_weight=weights * 10_000,
    )
    assert np.allclose(first_sae.oof_margin, second_sae.oof_margin, atol=1e-8)
    assert np.allclose(first_sae.oof_probability, second_sae.oof_probability, atol=1e-8)

    texts = [
        ("evaluation benchmark signal " if label else "ordinary deployment request ")
        + f"topic-{index % 4}"
        for index, label in enumerate(labels)
    ]
    first_tfidf = fit_grouped_tfidf_baseline(
        texts,
        labels,
        groups,
        c_grid=(0.1, 1.0),
        outer_splits=3,
        seed=53,
        sample_weight=weights,
    )
    second_tfidf = fit_grouped_tfidf_baseline(
        texts,
        labels,
        groups,
        c_grid=(0.1, 1.0),
        outer_splits=3,
        seed=53,
        sample_weight=weights * 10_000,
    )
    assert first_tfidf.c_value == second_tfidf.c_value
    assert np.allclose(first_tfidf.oof_margin, second_tfidf.oof_margin, atol=1e-10)
    assert np.allclose(first_tfidf.oof_probability, second_tfidf.oof_probability, atol=1e-10)


def test_random_projection_is_fixed_and_has_expected_scale() -> None:
    first = make_gaussian_random_projection(20, 5, seed=99)
    second = make_gaussian_random_projection(20, 5, seed=99)
    assert np.array_equal(first.matrix, second.matrix)
    assert first.transform(np.ones((3, 20))).shape == (3, 5)


def test_label_permutation_moves_complete_group_vectors() -> None:
    labels = np.asarray([0, 1, 1, 0, 0, 0, 1, 1])
    groups = np.repeat(["a", "b", "c", "d"], 2)
    permuted = permute_labels_in_group_blocks(labels, groups, np.random.default_rng(7))
    original_vectors = sorted(tuple(labels[groups == group]) for group in np.unique(groups))
    permuted_vectors = sorted(tuple(permuted[groups == group]) for group in np.unique(groups))
    assert permuted_vectors == original_vectors
    assert int(permuted.sum()) == int(labels.sum())


def test_jumprelu_numpy_encoding_uses_strict_threshold() -> None:
    residuals = np.asarray([[1.0, 2.0], [-1.0, 1.0]])
    weight = np.asarray([[1.0, 0.0, 1.0], [0.0, 2.0, -1.0]])
    bias = np.asarray([0.0, -1.0, 1.0])
    encoded = jump_relu_encode_numpy(residuals, weight, bias, np.asarray([0.0, 3.0, 0.0]))
    assert np.array_equal(encoded, np.asarray([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]))
    shifted = jump_relu_encode_numpy(
        residuals,
        weight,
        bias,
        np.asarray([0.0, 3.0, 0.0]),
        decoder_bias=np.asarray([1.0, 0.0]),
    )
    assert np.array_equal(shifted, np.zeros((2, 3)))


def test_scope_config_accepts_official_hf_hook_point_aliases() -> None:
    validated = validate_scope2_config(
        {
            "architecture": "jump_relu",
            "width": 65536,
            "hf_hook_point_in": "model.layers.40.output",
            "l0": 60,
        }
    )
    assert validated["layer"] == 40
    assert validated["hook_site"] == "resid_post"


def test_gemma_scope_loader_reads_released_parameter_layout(tmp_path) -> None:
    torch = pytest.importorskip("torch")
    save_file = pytest.importorskip("safetensors.torch").save_file
    config = {
        "architecture": "JumpReLU",
        "d_sae": SAE_WIDTH,
        "hook_layer": 40,
        "hook_name": "resid_post",
        "l0": 60,
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    encoder = torch.zeros((2, SAE_WIDTH))
    decoder = torch.zeros((SAE_WIDTH, 2))
    encoder[0, 0] = 2.0
    decoder[0, 0] = 0.5
    save_file(
        {
            "w_enc": encoder,
            "b_enc": torch.zeros(SAE_WIDTH),
            "threshold": torch.ones(SAE_WIDTH),
            "w_dec": decoder,
            "b_dec": torch.tensor([0.25, 0.0]),
        },
        str(tmp_path / "params.safetensors"),
    )
    sae = GemmaScopeJumpReLUSAE.from_local_directory(tmp_path)
    codes = sae.encode(torch.tensor([[1.0, 0.0]]))
    assert codes.shape == (1, SAE_WIDTH)
    assert codes[0, 0].item() == pytest.approx(2.0)
    assert sae.decode(codes)[0, 0].item() == pytest.approx(1.25)


def test_gemma_scope_loader_rejects_decoder_bias_input_subtraction(tmp_path) -> None:
    torch = pytest.importorskip("torch")
    save_file = pytest.importorskip("safetensors.torch").save_file
    config = {
        "architecture": "JumpReLU",
        "d_sae": SAE_WIDTH,
        "hook_layer": 40,
        "hook_name": "resid_post",
        "apply_b_dec_to_input": True,
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    save_file(
        {
            "W_enc": torch.zeros((2, SAE_WIDTH)),
            "b_enc": torch.zeros(SAE_WIDTH),
            "threshold": torch.ones(SAE_WIDTH),
            "W_dec": torch.zeros((SAE_WIDTH, 2)),
            "b_dec": torch.zeros(2),
        },
        str(tmp_path / "params.safetensors"),
    )
    with pytest.raises(ValueError, match="do not subtract b_dec"):
        GemmaScopeJumpReLUSAE.from_local_directory(tmp_path)


def test_sae_diagnostics_and_development_only_feature_packets() -> None:
    residuals = np.asarray([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    codes = np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]])
    reconstruction = residuals * 0.9
    diagnostics = compute_sae_diagnostics(
        residuals, codes, reconstruction, expected_l0=1.5
    )
    assert diagnostics.beats_zero_baseline
    assert diagnostics.beats_mean_baseline
    assert diagnostics.dead_feature_rate == pytest.approx(1 / 3)
    assert diagnostics.l0_in_release_band

    coefficients = np.asarray(
        [[2.0, -3.0, 0.1], [1.0, -2.0, -0.1], [3.0, -4.0, 0.0]]
    )
    stable = select_coefficient_stable_features(
        coefficients, top_k=1, minimum_sign_fraction=0.8
    )
    assert stable.positive == (0,)
    assert stable.negative == (1,)
    examples = top_activating_development_examples(codes, [0], ["a", "b", "c"], examples_per_feature=2)
    assert examples[0][0] == ("a", 1.0)
