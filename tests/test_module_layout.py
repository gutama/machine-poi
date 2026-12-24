"""Shared helpers extracted from the larger modules, and their old import paths."""

from unittest.mock import MagicMock, patch

import pytest

from machine_poi import activation_hooks, attention_transport, cli, layer_selection
from machine_poi import llm_adapters, llm_wrapper, steerer, steering_config
from machine_poi.device import resolve_device


def test_moved_names_stay_importable_from_their_original_modules():
    assert llm_wrapper.ActivationHook is activation_hooks.ActivationHook
    assert llm_wrapper.kv_share_source_map is attention_transport.kv_share_source_map
    for name in ("SteeringConfig", "SteeringError", "InvalidConfigError",
                 "InvalidLayerError", "ModelNotLoadedError"):
        assert getattr(steerer, name) is getattr(steering_config, name)
    for name in ("select_target_layers", "select_workspace_layers", "layer_distribution_scale"):
        assert getattr(steerer, name) is getattr(layer_selection, name)


@pytest.mark.parametrize("cuda, mps, expected", [
    (True, True, "cuda"), (False, True, "mps"), (False, False, "cpu"),
])
def test_device_preference_and_explicit_override(cuda, mps, expected):
    with patch("torch.cuda.is_available", return_value=cuda), \
            patch("torch.backends.mps.is_available", return_value=mps):
        assert resolve_device() == expected
        assert resolve_device("cpu") == "cpu"


def test_forward_hooks_are_removed_when_registration_fails():
    registered, broken = MagicMock(), MagicMock()
    broken.register_forward_hook.side_effect = RuntimeError("no hooks")
    with pytest.raises(RuntimeError, match="no hooks"):
        with activation_hooks.forward_hooks([(registered, print), (broken, print)]):
            pytest.fail("entered the block without every hook")
    registered.register_forward_hook.return_value.remove.assert_called_once_with()


def test_chat_messages_order_system_history_and_prompt():
    history = [{"role": "assistant", "content": "earlier"}]
    messages = llm_adapters.chat_messages("now", "rules", history)
    assert [m["content"] for m in messages] == ["rules", "earlier", "now"]
    assert history == [{"role": "assistant", "content": "earlier"}]
    assert llm_adapters.chat_messages("now") == [{"role": "user", "content": "now"}]


@pytest.mark.parametrize("provider, default", [
    ("openai", "gpt-4o-mini"), ("gemini", "gemini-2.0-flash"), ("ollama", "qwen2.5:7b"),
])
def test_graph_llm_uses_the_provider_default_unless_a_model_is_named(provider, default):
    with patch.object(llm_adapters, f"create_{provider}_adapter") as create:
        cli.create_graph_llm(provider)
        cli.create_graph_llm(provider, "custom")
    assert [call.kwargs["model_name"] for call in create.call_args_list] == [default, "custom"]
