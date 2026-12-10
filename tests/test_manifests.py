# Copyright 2026 The mcp-gemini-google-search Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Cross-file consistency checks for the bundled plugin manifests.

The Claude Code and Codex plugins are built from this repository, so the
version and server name they declare live in several JSON files at once.
Nothing at runtime reads them together; this module is what keeps them from
drifting apart between releases.
"""

from __future__ import annotations

from itertools import starmap
import os
from pathlib import Path
import re
from typing import Any

import orjson
import pytest

from mcp_gemini_search.config import (
    CONFIG_ENV_VARS,
    ENV_GEMINI_API_KEY,
    ENV_GEMINI_DEEP_RESEARCH_AGENT,
    ENV_GEMINI_ENABLE_CODE_EXECUTION,
    ENV_GEMINI_ENABLE_URL_CONTEXT,
    ENV_GEMINI_MODEL,
    ENV_GEMINI_SERVICE_TIER,
    ENV_GOOGLE_API_KEY,
    ENV_GOOGLE_CLOUD_LOCATION,
    ENV_GOOGLE_CLOUD_PROJECT,
    ENV_GOOGLE_GENAI_USE_VERTEXAI,
    ENV_PREFIX,
    ServerConfig,
    load_config_from_env,
    prune_valueless_env,
)
from mcp_gemini_search.server import SERVER_NAME


REPO_ROOT = Path(__file__).resolve().parent.parent

CLAUDE_PLUGIN = ".claude-plugin/plugin.json"
CLAUDE_MARKETPLACE = ".claude-plugin/marketplace.json"
CODEX_PLUGIN = ".codex-plugin/plugin.json"
CODEX_MARKETPLACE = ".agents/plugins/marketplace.json"
MCP_CONFIG = ".mcp.json"
README = "README.md"

# Every field that declares the plugin version. The release workflow refuses
# to publish a final release whose tag differs from these.
VERSION_FIELDS: tuple[tuple[str, tuple[str | int, ...]], ...] = (
    (CLAUDE_PLUGIN, ("version",)),
    (CODEX_PLUGIN, ("version",)),
    (CLAUDE_MARKETPLACE, ("plugins", 0, "version")),
    (CLAUDE_MARKETPLACE, ("version",)),
)

# Every field that names the plugin, its marketplace entry, or its MCP server.
NAME_FIELDS: tuple[tuple[str, tuple[str | int, ...]], ...] = (
    (CLAUDE_PLUGIN, ("name",)),
    (CODEX_PLUGIN, ("name",)),
    (CLAUDE_MARKETPLACE, ("name",)),
    (CLAUDE_MARKETPLACE, ("plugins", 0, "name")),
    (CODEX_MARKETPLACE, ("name",)),
    (CODEX_MARKETPLACE, ("plugins", 0, "name")),
)

_RELEASE_VERSION = re.compile(r"^\d+\.\d+\.\d+$")

_USER_CONFIG_REF = re.compile(r"\$\{user_config\.([^}]+)\}")


def _load(relative_path: str) -> Any:
    """Parse a JSON file relative to the repository root."""
    return orjson.loads((REPO_ROOT / relative_path).read_bytes())


def _dig(document: Any, path: tuple[str | int, ...]) -> Any:
    """Follow ``path`` (mapping keys and sequence indexes) into ``document``."""
    for key in path:
        document = document[key]
    return document


def _describe(relative_path: str, path: tuple[str | int, ...]) -> str:
    """Render a manifest field as ``file:key[0].key`` for assertion messages."""
    rendered = "".join(f"[{key}]" if isinstance(key, int) else f".{key}" for key in path)
    return f"{relative_path}{rendered}"


def test_manifest_versions_agree() -> None:
    """Every plugin manifest declares the same release version."""
    declared = {_describe(file, path): _dig(_load(file), path) for file, path in VERSION_FIELDS}

    assert len(set(declared.values())) == 1, f"plugin manifest versions differ: {declared}"


@pytest.mark.parametrize(("file", "path"), VERSION_FIELDS, ids=list(starmap(_describe, VERSION_FIELDS)))
def test_manifest_version_is_a_final_release(file: str, path: tuple[str | int, ...]) -> None:
    """Plugin versions are ``MAJOR.MINOR.PATCH``; pre-release tags publish to PyPI only."""
    version = _dig(_load(file), path)

    assert isinstance(version, str)
    assert _RELEASE_VERSION.match(version), f"{_describe(file, path)} = {version!r} is not MAJOR.MINOR.PATCH"


@pytest.mark.parametrize(("file", "path"), NAME_FIELDS, ids=list(starmap(_describe, NAME_FIELDS)))
def test_manifest_names_match_server_name(file: str, path: tuple[str | int, ...]) -> None:
    """The plugin and marketplace entries carry the MCP server's own name."""
    assert _dig(_load(file), path) == SERVER_NAME


def test_mcp_config_registers_exactly_the_server() -> None:
    """The bundled ``.mcp.json`` registers this server under its own name and nothing else."""
    servers = _load(MCP_CONFIG)["mcpServers"]

    assert set(servers) == {SERVER_NAME}


def test_readme_embeds_the_bundled_mcp_config() -> None:
    """The README's copy of ``.mcp.json`` is byte-for-byte the shipped file, modulo formatting."""
    readme = (REPO_ROOT / README).read_text(encoding="utf-8")
    match = re.search(r"register the server from the same `\.mcp\.json`[^\n]*\n\n```json\n(.*?)```", readme, re.DOTALL)

    assert match is not None, "README no longer embeds .mcp.json after the 'same .mcp.json' sentence"
    assert orjson.loads(match.group(1)) == _load(MCP_CONFIG)


def _plugin_options() -> dict[str, dict[str, Any]]:
    """Return the option fields the Claude Code plugin asks its user for."""
    return _load(CLAUDE_PLUGIN)["userConfig"]


def _server_env() -> dict[str, str]:
    """Return the ``env`` table the bundled ``.mcp.json`` starts the server with."""
    return _load(MCP_CONFIG)["mcpServers"][SERVER_NAME]["env"]


def _render_like_claude_code(options: dict[str, str]) -> dict[str, str]:
    """Substitute plugin options into the server ``env`` table the way Claude Code does.

    Claude Code replaces each ``${user_config.KEY}`` with the saved value, and
    with an empty string for an optional field that has neither a saved value
    nor a default.
    """
    return {
        name: _USER_CONFIG_REF.sub(lambda ref: options.get(ref[1], ""), value) for name, value in _server_env().items()
    }


def test_plugin_options_cover_every_server_setting() -> None:
    """Each setting the server reads has a plugin option of the same name, so none can only be set from a shell."""
    assert set(_plugin_options()) == set(CONFIG_ENV_VARS)


def test_mcp_env_passes_each_plugin_option_as_its_prefixed_variable() -> None:
    """Every option reaches the server under ``MCP_GEMINI_<NAME>``, and no entry references an undeclared option."""
    assert _server_env() == {ENV_PREFIX + name: f"${{user_config.{name}}}" for name in _plugin_options()}


@pytest.mark.parametrize("name", sorted(CONFIG_ENV_VARS))
def test_plugin_option_is_an_optional_string_without_a_default(name: str) -> None:
    """An option must be able to stay unset, because unset is what hands the setting back to the shell.

    A required field could not be left empty. A default would be substituted
    into the prefixed variable, which outranks the shell's unprefixed one, so
    an exported setting would silently stop working. A boolean field has no
    unset position to begin with, and a ``false`` for the Vertex AI switch
    refuses the Application Default Credentials fallback.
    """
    field = _plugin_options()[name]

    assert field["type"] == "string"
    assert "default" not in field
    assert "required" not in field
    assert field["title"].strip()
    assert field["description"].strip()


def test_only_api_keys_and_project_are_sensitive_plugin_options() -> None:
    """The two keys and the Vertex AI project go to secure storage; the rest are plain settings a user can read back."""
    sensitive = {name for name, field in _plugin_options().items() if field.get("sensitive")}

    assert sensitive == {ENV_GOOGLE_API_KEY, ENV_GEMINI_API_KEY, ENV_GOOGLE_CLOUD_PROJECT}


@pytest.mark.parametrize(
    "verbatim", [False, True], ids=["claude code substitutes an empty string", "codex passes the reference through"]
)
@pytest.mark.usefixtures("isolated_environ")
def test_unset_plugin_options_leave_the_shell_environment_in_charge(
    verbatim: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no option filled in, the bundled config adds nothing and the exported variables decide."""
    for name, value in (_server_env() if verbatim else _render_like_claude_code({})).items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv(ENV_GEMINI_API_KEY, "shell-key")
    monkeypatch.setenv(ENV_GEMINI_MODEL, "shell-model")
    monkeypatch.setenv(ENV_GEMINI_ENABLE_URL_CONTEXT, "1")

    assert set(prune_valueless_env()) == set(_server_env())
    assert load_config_from_env(os.getenv) == ServerConfig(model="shell-model", api_key="shell-key", url_context=True)


@pytest.mark.usefixtures("isolated_environ")
def test_filled_plugin_options_outrank_the_shell_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """A filled option wins over the same setting exported in the shell, and an unfilled one still falls back."""
    options = {
        ENV_GEMINI_MODEL: "option-model",
        ENV_GOOGLE_GENAI_USE_VERTEXAI: "true",
        ENV_GOOGLE_CLOUD_PROJECT: "option-project",
        ENV_GEMINI_ENABLE_URL_CONTEXT: "true",
        ENV_GEMINI_ENABLE_CODE_EXECUTION: "false",
        ENV_GEMINI_DEEP_RESEARCH_AGENT: "deep-research-max-preview-04-2026",
        ENV_GEMINI_SERVICE_TIER: "flex",
    }
    for name, value in _render_like_claude_code(options).items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv(ENV_GEMINI_API_KEY, "shell-key")
    monkeypatch.setenv(ENV_GEMINI_MODEL, "shell-model")
    monkeypatch.setenv(ENV_GOOGLE_CLOUD_PROJECT, "shell-project")
    monkeypatch.setenv(ENV_GOOGLE_CLOUD_LOCATION, "us-central1")
    monkeypatch.setenv(ENV_GEMINI_ENABLE_CODE_EXECUTION, "1")

    unfilled = {ENV_GOOGLE_API_KEY, ENV_GEMINI_API_KEY, ENV_GOOGLE_CLOUD_LOCATION}
    assert set(prune_valueless_env()) == {ENV_PREFIX + name for name in unfilled}
    assert load_config_from_env(os.getenv) == ServerConfig(
        model="option-model",
        vertexai=True,
        project="option-project",
        location="us-central1",
        url_context=True,
        code_execution=False,
        deep_research_agent="deep-research-max-preview-04-2026",
        service_tier="flex",
    )
