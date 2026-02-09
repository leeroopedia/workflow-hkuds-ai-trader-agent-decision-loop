"""
Runtime configuration management and conversation extraction utilities.

Provides:
- Runtime config read/write via a JSON file (RUNTIME_ENV_PATH)
- Conversation payload parsing to extract final assistant responses
- Tool message extraction from LangChain agent responses
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional


def _resolve_runtime_env_path() -> str:
    """Resolve the path to the runtime environment JSON file.

    Strategy:
        1. Read RUNTIME_ENV_PATH from environment (.env).
        2. If the path is relative, resolve it from the project root.
        3. Ensure the parent directory exists.

    Returns:
        Absolute path string for the runtime env file.
    """
    path = os.environ.get("RUNTIME_ENV_PATH")
    if not path:
        path = "data/.runtime_env.json"

    if not os.path.isabs(path):
        base_dir = Path(__file__).resolve().parents[2]
        path = str(base_dir / path)

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    return path


def _load_runtime_env() -> Dict[str, Any]:
    """Load the runtime environment dictionary from disk."""
    path = _resolve_runtime_env_path()
    try:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return data
    except Exception:
        pass
    return {}


def get_config_value(key: str, default: Any = None) -> Any:
    """Read a configuration value from the runtime env or OS environment.

    Args:
        key: Configuration key to look up.
        default: Fallback value if not found.

    Returns:
        The configuration value, or *default* if not set.
    """
    runtime_env = _load_runtime_env()
    if key in runtime_env:
        return runtime_env[key]
    return os.getenv(key, default)


def write_config_value(key: str, value: Any) -> None:
    """Persist a configuration value to the runtime env file.

    Args:
        key: Configuration key.
        value: Value to store (must be JSON-serializable).
    """
    path = _resolve_runtime_env_path()
    runtime_env = _load_runtime_env()
    runtime_env[key] = value
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(runtime_env, f, ensure_ascii=False, indent=4)
    except Exception as e:
        print(f"Error writing config to {path}: {e}")


# ---------------------------------------------------------------------------
# Conversation extraction helpers
# ---------------------------------------------------------------------------

def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    """Get a field from a dict or object attribute."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _get_nested(obj: Any, path: List[str], default: Any = None) -> Any:
    """Traverse a nested dict/object path."""
    current = obj
    for key in path:
        current = _get_field(current, key, None)
        if current is None:
            return default
    return current


def extract_conversation(conversation: dict, output_type: str) -> Any:
    """Extract information from a LangChain agent conversation payload.

    Args:
        conversation: A mapping containing ``"messages"`` (list of dicts or
            LangChain message objects).
        output_type:
            ``"final"`` - return the model's final answer content string.
            ``"all"`` - return the full messages list.

    Returns:
        For ``"final"``: the last assistant content string, or ``None``.
        For ``"all"``: the original messages list.

    Raises:
        ValueError: If *output_type* is not ``"final"`` or ``"all"``.
    """
    messages = _get_field(conversation, "messages", []) or []

    if output_type == "all":
        return messages

    if output_type == "final":
        # Prefer the last message with finish_reason == "stop" and non-empty content.
        for msg in reversed(messages):
            finish_reason = _get_nested(msg, ["response_metadata", "finish_reason"])
            content = _get_field(msg, "content")
            if finish_reason == "stop" and isinstance(content, str) and content.strip():
                return content

        # Fallback: last AI-like message with non-empty content and not a tool call.
        for msg in reversed(messages):
            content = _get_field(msg, "content")
            additional_kwargs = _get_field(msg, "additional_kwargs", {}) or {}
            tool_calls = (
                additional_kwargs.get("tool_calls")
                if isinstance(additional_kwargs, dict)
                else getattr(additional_kwargs, "tool_calls", None)
            )
            is_tool_invoke = isinstance(tool_calls, list)
            has_tool_call_id = _get_field(msg, "tool_call_id") is not None
            tool_name = _get_field(msg, "name")
            is_tool_message = has_tool_call_id or isinstance(tool_name, str)

            if not is_tool_invoke and not is_tool_message and isinstance(content, str) and content.strip():
                return content

        return None

    raise ValueError("output_type must be 'final' or 'all'")


def extract_tool_messages(conversation: dict) -> List[Any]:
    """Return all ToolMessage-like entries from the conversation.

    A tool message is identified by having a non-empty ``tool_call_id`` or
    a string ``name`` without a ``finish_reason`` (which AI messages have).

    Args:
        conversation: Agent response dict containing ``"messages"``.

    Returns:
        List of tool message dicts/objects.
    """
    messages = _get_field(conversation, "messages", []) or []
    tool_messages: List[Any] = []
    for msg in messages:
        tool_call_id = _get_field(msg, "tool_call_id")
        name = _get_field(msg, "name")
        finish_reason = _get_nested(msg, ["response_metadata", "finish_reason"])
        if tool_call_id or (isinstance(name, str) and not finish_reason):
            tool_messages.append(msg)
    return tool_messages
