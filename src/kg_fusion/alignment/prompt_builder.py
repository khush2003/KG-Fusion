"""Build LLM prompts from Jinja2 templates stored in YAML files."""

from __future__ import annotations

from pathlib import Path

import structlog
import yaml
from jinja2 import Environment, BaseLoader

logger = structlog.get_logger(__name__)


class PromptBuilder:
    """Load a YAML prompt template containing Jinja2 markup and render it.

    The expected YAML structure is::

        system: "You are an expert at knowledge graph alignment..."
        user: |
          Here are triplets from Knowledge Graph A ({{ graph_a_name }}):
          {{ graph_a_text }}
          ...

    The rendered output is a list of message dicts suitable for passing
    directly to an LLM client.
    """

    def __init__(self, template_path: str | Path) -> None:
        self._template_path = Path(template_path)
        self._template_data: dict[str, str] | None = None
        self._jinja_env = Environment(loader=BaseLoader(), keep_trailing_newline=True)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_template(self) -> dict[str, str]:
        """Load and cache the raw YAML template data."""
        if self._template_data is not None:
            return self._template_data

        logger.debug("loading_prompt_template", path=str(self._template_path))
        raw = self._template_path.read_text(encoding="utf-8")
        data = yaml.safe_load(raw)

        if not isinstance(data, dict):
            raise ValueError(
                f"Prompt template must be a YAML mapping, got {type(data).__name__}"
            )
        if "system" not in data or "user" not in data:
            raise ValueError(
                "Prompt template must contain 'system' and 'user' keys"
            )

        self._template_data = data
        return data

    def _render(self, template_str: str, variables: dict[str, str]) -> str:
        """Render a Jinja2 template string with the given variables."""
        template = self._jinja_env.from_string(template_str)
        return template.render(**variables)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build(
        self,
        graph_a_text: str,
        graph_b_text: str,
        graph_a_name: str,
        graph_b_name: str,
    ) -> list[dict[str, str]]:
        """Render the prompt template and return a message list.

        Returns a list of dicts with ``role`` and ``content`` keys,
        e.g. ``[{"role": "system", ...}, {"role": "user", ...}]``.
        """
        data = self._load_template()
        variables = {
            "graph_a_text": graph_a_text,
            "graph_b_text": graph_b_text,
            "graph_a_name": graph_a_name,
            "graph_b_name": graph_b_name,
        }

        messages: list[dict[str, str]] = []

        system_content = self._render(data["system"], variables)
        messages.append({"role": "system", "content": system_content})

        user_content = self._render(data["user"], variables)
        messages.append({"role": "user", "content": user_content})

        # Support optional assistant-prefill or extra turns in template.
        if "assistant" in data:
            assistant_content = self._render(data["assistant"], variables)
            messages.append({"role": "assistant", "content": assistant_content})

        return messages
