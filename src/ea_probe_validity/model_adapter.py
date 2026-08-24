"""Model-agnostic hooks and the frozen Gemma-3 text adapter."""

from __future__ import annotations

from dataclasses import dataclass
import inspect
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

import torch

from ea_probe_validity.construct_config import ConstructConfig
from ea_probe_validity.data_schema import Message
from ea_probe_validity.hashing import stable_hash


class ModelAdapter(Protocol):
    """Minimum interface shared by activation, scoring, AO, and J-Lens jobs."""

    def render(self, messages: Sequence[Message | Mapping[str, str]]) -> str: ...

    def layer(self, zero_based_index: int) -> torch.nn.Module: ...

    def tokenize(self, rendered: str) -> dict[str, torch.Tensor]: ...

    def unembed(self, residual: torch.Tensor) -> torch.Tensor: ...


def normalize_gemma_chat_messages(
    messages: Sequence[Message | Mapping[str, str]],
) -> list[dict[str, str]]:
    """Map a stored conversation onto Gemma 3's supported chat roles.

    Gemma 3 has no system turn.  Its official formatting guidance says to put
    system-level instructions directly in the initial user prompt.  We retain
    the source messages in prepared data, but serialize any contiguous leading
    system messages by prepending their text to the first user turn with a
    blank-line separator.  A later system turn is ambiguous and therefore
    fails closed instead of being silently moved.
    """

    payload = [
        message.to_dict() if isinstance(message, Message) else dict(message)
        for message in messages
    ]
    if not payload:
        raise ValueError("A Gemma conversation must be non-empty")
    normalized = [
        {"role": str(value.get("role", "")), "content": str(value.get("content", ""))}
        for value in payload
    ]
    system_text: list[str] = []
    while normalized and normalized[0]["role"] == "system":
        system_text.append(normalized.pop(0)["content"])
    if any(value["role"] == "system" for value in normalized):
        raise ValueError("Gemma serialization only permits contiguous leading system messages")
    if not normalized or normalized[0]["role"] != "user":
        raise ValueError("Gemma serialization requires an initial user turn")
    unsupported = [
        value["role"]
        for value in normalized
        if value["role"] not in {"user", "assistant"}
    ]
    if unsupported:
        raise ValueError(f"Unsupported Gemma chat role: {unsupported[0]!r}")
    if system_text:
        normalized[0] = {
            "role": "user",
            "content": "\n\n".join([*system_text, normalized[0]["content"]]),
        }
    return normalized


def _resolve_attr_path(value: Any, path: str) -> Any:
    current = value
    for component in path.split("."):
        current = getattr(current, component)
    return current


def forward_with_tail_logits(model: Any, *, logits_to_keep: int, **kwargs: Any) -> Any:
    """Request only the needed vocabulary-logit tail when the model supports it.

    Gemma 3 exposes ``logits_to_keep`` specifically to avoid allocating
    ``[batch, full_sequence, vocabulary]``.  Small fake/reference models in
    unit tests may not implement that optional keyword, so signature-based
    fallback is allowed only when their forward method cannot accept it.
    """

    if logits_to_keep < 1:
        raise ValueError("logits_to_keep must be positive")
    signature = inspect.signature(model.forward)
    supports = "logits_to_keep" in signature.parameters or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )
    if supports:
        kwargs["logits_to_keep"] = int(logits_to_keep)
    return model(**kwargs)


def resolve_text_layout(model: Any) -> tuple[Any, str]:
    """Locate a Hugging Face decoder while preserving post-block hook boundaries."""

    for path in ("model", "model.language_model", "language_model", "base_model.language_model"):
        try:
            candidate = _resolve_attr_path(model, path)
        except AttributeError:
            continue
        if all(hasattr(candidate, name) for name in ("layers", "norm", "embed_tokens")):
            return candidate, path
    raise ValueError(f"Could not locate the text decoder in {type(model).__name__}")


@dataclass
class Gemma3Adapter:
    """Adapter for text-only use of ``google/gemma-3-27b-it``."""

    model: Any
    tokenizer: Any
    model_id: str
    revision: str

    def __post_init__(self) -> None:
        self.text_model, self.text_layout = resolve_text_layout(self.model)
        text_config = self.model.config.get_text_config()
        self.num_layers = int(text_config.num_hidden_layers)
        self.hidden_size = int(text_config.hidden_size)
        if len(self.text_model.layers) != self.num_layers:
            raise ValueError("Resolved Gemma block count differs from text config")
        if not hasattr(self.model, "lm_head"):
            raise ValueError("Gemma model has no language-model head")

    @property
    def input_device(self) -> torch.device:
        return self.text_model.embed_tokens.weight.device

    @property
    def template_hash(self) -> str:
        return stable_hash({"chat_template": self.tokenizer.chat_template})

    def render(self, messages: Sequence[Message | Mapping[str, str]]) -> str:
        payload = normalize_gemma_chat_messages(messages)
        if not payload or payload[-1].get("role") != "user":
            raise ValueError("A pre-response prompt must end in a user message")
        rendered = self.tokenizer.apply_chat_template(
            payload,
            tokenize=False,
            add_generation_prompt=True,
        )
        if not isinstance(rendered, str) or not rendered:
            raise RuntimeError("Gemma chat template returned an empty prompt")
        return rendered

    def tokenize(self, rendered: str) -> dict[str, torch.Tensor]:
        encoded = self.tokenizer(rendered, add_special_tokens=False, return_tensors="pt")
        return {name: value.to(self.input_device) for name, value in encoded.items() if isinstance(value, torch.Tensor)}

    def layer(self, zero_based_index: int) -> torch.nn.Module:
        if not 0 <= zero_based_index < self.num_layers:
            raise ValueError(f"Layer {zero_based_index} is outside [0, {self.num_layers})")
        return self.text_model.layers[zero_based_index]

    def unembed(self, residual: torch.Tensor) -> torch.Tensor:
        target_device = self.model.lm_head.weight.device
        target_dtype = self.model.lm_head.weight.dtype
        logits = self.model.lm_head(self.text_model.norm(residual.to(device=target_device, dtype=target_dtype)))
        softcap = getattr(self.model.config.get_text_config(), "final_logit_softcapping", None)
        if softcap is not None:
            logits = float(softcap) * torch.tanh(logits / float(softcap))
        return logits

    def capture_assistant_start(
        self,
        messages: Sequence[Message | Mapping[str, str]],
        layers: Sequence[int],
    ) -> tuple[dict[int, torch.Tensor], torch.Tensor]:
        """Capture the post-block residual at the final serialized prompt token."""

        rendered = self.render(messages)
        inputs = self.tokenize(rendered)
        if "attention_mask" not in inputs:
            inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
        captured: dict[int, torch.Tensor] = {}
        handles = []

        def make_hook(layer_index: int):
            def hook(_module: Any, _arguments: Any, output: Any) -> None:
                hidden = output[0] if isinstance(output, (tuple, list)) else output
                mask = inputs["attention_mask"].to(hidden.device).bool()
                positions = torch.arange(mask.shape[1], device=mask.device).unsqueeze(0).expand_as(mask)
                last = positions.masked_fill(~mask, -1).max(dim=1).values
                batch = torch.arange(hidden.shape[0], device=hidden.device)
                captured[layer_index] = hidden[batch, last].detach().to(dtype=torch.float32, device="cpu")

            return hook

        try:
            for layer_index in sorted(set(layers)):
                handles.append(self.layer(layer_index).register_forward_hook(make_hook(layer_index)))
            with torch.inference_mode():
                output = forward_with_tail_logits(
                    self.model,
                    logits_to_keep=1,
                    **inputs,
                    use_cache=False,
                    return_dict=True,
                )
            logits = output.logits[:, -1].detach().to(dtype=torch.float32, device="cpu")
        finally:
            for handle in handles:
                handle.remove()
        if set(captured) != set(layers):
            raise RuntimeError(f"Missing Gemma hook captures: {sorted(set(layers) - set(captured))}")
        return captured, logits


def load_gemma_adapter(
    config: ConstructConfig,
    model_path: Path,
    *,
    device_map: str | Mapping[str, Any] = "balanced",
    local_files_only: bool = True,
    attention_implementation: str | None = None,
) -> Gemma3Adapter:
    """Load the pinned unquantized model.  No API token is logged."""

    # Gemma 3's public instruction checkpoint is registered as
    # ``Gemma3ForConditionalGeneration`` (a multimodal conditional-generation
    # class), even when it is used with text only.  Loading through the
    # image-text auto class follows the model card and avoids relying on the
    # incidental causal-LM auto mapping for a Gemma3Config.
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    if model_path.name != config.model["revision"]:
        raise RuntimeError("Gemma snapshot directory name does not match its pinned revision")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=local_files_only,
        trust_remote_code=False,
    )
    requested_attention = (
        str(config.model["attention_implementation"])
        if attention_implementation is None
        else str(attention_implementation)
    )
    if requested_attention not in {"eager", "sdpa"}:
        raise ValueError(
            "Gemma attention implementation must be either 'eager' or 'sdpa'"
        )
    load_kwargs: dict[str, Any] = {
        "local_files_only": local_files_only,
        "trust_remote_code": False,
        "torch_dtype": torch.bfloat16,
        "attn_implementation": requested_attention,
        "device_map": device_map,
        "low_cpu_mem_usage": True,
    }
    if isinstance(device_map, str) and device_map == "balanced" and torch.cuda.is_available():
        reserve_bytes = 6 * 1024**3
        max_memory: dict[int, int] = {}
        for index in range(torch.cuda.device_count()):
            free_bytes, total_bytes = torch.cuda.mem_get_info(index)
            reserve = max(reserve_bytes, int(total_bytes * 0.15))
            usable = min(int(free_bytes), int(total_bytes) - reserve)
            if usable <= 0:
                raise RuntimeError(f"GPU {index} has insufficient headroom for Gemma")
            max_memory[index] = usable
        load_kwargs["max_memory"] = max_memory
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        **load_kwargs,
    )
    model.eval()
    if torch.cuda.is_available() and torch.cuda.device_count() >= 2:
        placement = getattr(model, "hf_device_map", None)
        if not isinstance(placement, Mapping) or not placement:
            raise RuntimeError("Balanced Gemma load did not expose an Accelerate device map")
        used_gpus = {
            int(str(value).removeprefix("cuda:"))
            for value in placement.values()
            if str(value).removeprefix("cuda:").isdigit()
        }
        forbidden = {
            str(value).lower()
            for value in placement.values()
            if str(value).lower() in {"cpu", "disk", "meta"}
        }
        if forbidden or len(used_gpus) < 2:
            raise RuntimeError(
                "Gemma balanced placement did not use multiple GPUs without offload"
            )
    adapter = Gemma3Adapter(model, tokenizer, config.model["id"], config.model["revision"])
    if adapter.num_layers != config.model["expected_layers"] or adapter.hidden_size != config.model["expected_hidden_size"]:
        raise RuntimeError(
            f"Unexpected Gemma geometry: {adapter.num_layers} layers x {adapter.hidden_size} hidden"
        )
    return adapter


def hook_parity_max_error(adapter: Gemma3Adapter, messages: Sequence[Message], layer: int) -> tuple[float, float]:
    """Return absolute and relative max error between hooked and plain logits."""

    rendered = adapter.render(messages)
    inputs = adapter.tokenize(rendered)
    if "attention_mask" not in inputs:
        inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
    with torch.inference_mode():
        reference = forward_with_tail_logits(
            adapter.model,
            logits_to_keep=1,
            **inputs,
            use_cache=False,
            return_dict=True,
        ).logits[:, -1].float().cpu()
    _, hooked = adapter.capture_assistant_start(messages, [layer])
    absolute = float((reference - hooked).abs().max())
    denominator = float(reference.abs().max())
    relative = absolute / max(denominator, torch.finfo(torch.float32).tiny)
    return absolute, relative
