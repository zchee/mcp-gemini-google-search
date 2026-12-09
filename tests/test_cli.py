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

"""Tests for CLI event-loop backend selection."""

from __future__ import annotations

import logging
import os
import sys
from typing import TYPE_CHECKING, Any

from google import genai
import pytest

from mcp_gemini_search import cli
from mcp_gemini_search.config import (
    DEFAULT_DEEP_RESEARCH_AGENT,
    ENV_CODEX_HOME,
    ENV_GEMINI_API_KEY,
    ENV_GEMINI_DEEP_RESEARCH_AGENT,
    ENV_GOOGLE_API_KEY,
    ENV_GOOGLE_APPLICATION_CREDENTIALS,
    ENV_GOOGLE_CLOUD_PROJECT,
    ENV_GOOGLE_GENAI_USE_VERTEXAI,
    ENV_PREFIX,
)
from mcp_gemini_search.research import DeepResearchService
from mcp_gemini_search.search import GoogleSearchService
from tests._helpers import write_authorized_user_adc


if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.skipif(sys.platform == "win32", reason="uvloop is a non-Windows dependency")
def test_backend_options_enable_uvloop() -> None:
    """Uvloop is installed on POSIX platforms and selected for anyio."""
    assert cli._backend_options() == {"use_uvloop": True}


@pytest.mark.parametrize(
    ("agent", "want_agent"),
    [
        ("", DEFAULT_DEEP_RESEARCH_AGENT),
        ("deep-research-max-preview-04-2026", "deep-research-max-preview-04-2026"),
    ],
    ids=["default agent", "max agent"],
)
@pytest.mark.usefixtures("isolated_environ")
def test_run_wires_deep_research_service_agent(
    monkeypatch: pytest.MonkeyPatch,
    agent: str,
    want_agent: str,
) -> None:
    """The CLI always constructs Deep Research with the configured agent."""
    for key in (
        ENV_GOOGLE_API_KEY,
        ENV_GOOGLE_CLOUD_PROJECT,
        ENV_GOOGLE_GENAI_USE_VERTEXAI,
        ENV_GEMINI_DEEP_RESEARCH_AGENT,
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv(ENV_GEMINI_API_KEY, "dummy")
    if agent:
        monkeypatch.setenv(ENV_GEMINI_DEEP_RESEARCH_AGENT, agent)

    sentinel = object()
    created: dict[str, object] = {}
    run_call: dict[str, object] = {}

    def fake_create_server(
        service: GoogleSearchService,
        research: DeepResearchService,
    ) -> object:
        created["service"] = service
        created["research"] = research
        return sentinel

    def fake_run(func: object, *args: object, **kwargs: object) -> None:
        run_call["func"] = func
        run_call["args"] = args
        run_call["kwargs"] = kwargs

    monkeypatch.setattr(cli, "create_server", fake_create_server)
    monkeypatch.setattr(cli.anyio, "run", fake_run)

    cli._run("")

    assert isinstance(created["service"], GoogleSearchService)
    research = created["research"]
    assert isinstance(research, DeepResearchService)
    assert research._agent == want_agent
    assert run_call["func"] is cli._serve
    assert run_call["args"] == (sentinel, "")
    kwargs = run_call["kwargs"]
    assert isinstance(kwargs, dict)
    assert "backend_options" in kwargs


@pytest.mark.usefixtures("isolated_environ")
def test_run_loads_client_dotenv_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A GEMINI_API_KEY stored only in the Codex dotenv is enough to start the server."""
    (tmp_path / ".env").write_text(f'{ENV_GEMINI_API_KEY}="dotenv-key"\n', encoding="utf-8")
    monkeypatch.setenv(ENV_CODEX_HOME, str(tmp_path))
    for key in (
        ENV_GOOGLE_API_KEY,
        ENV_GEMINI_API_KEY,
        ENV_GOOGLE_CLOUD_PROJECT,
        ENV_GOOGLE_GENAI_USE_VERTEXAI,
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(cli, "create_server", lambda _service, _research: object())
    monkeypatch.setattr(cli.anyio, "run", lambda *_args, **_kwargs: None)

    with caplog.at_level(logging.INFO, logger="mcp_gemini_search"):
        cli._run("")

    assert "parsed codex dotenv" in caplog.text
    assert "dotenv-key" not in caplog.text


@pytest.mark.usefixtures("isolated_environ")
def test_run_ignores_unexpanded_client_config_placeholder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A key entry the launching client never expanded must not outrank the Codex dotenv key.

    Codex CLI passes an MCP ``env`` table through without substituting
    ``${VAR}``, so the bundled `.mcp.json` reaches the server as literal text.
    The environment is pruned before the dotenv file is imported, otherwise the
    placeholder would both shadow the file and be used as the API key.
    """
    (tmp_path / ".env").write_text(f'{ENV_PREFIX}{ENV_GOOGLE_API_KEY}="dotenv-key"\n', encoding="utf-8")
    monkeypatch.setenv(ENV_CODEX_HOME, str(tmp_path))
    monkeypatch.setenv(ENV_PREFIX + ENV_GOOGLE_API_KEY, "${GOOGLE_API_KEY:-}")
    monkeypatch.setenv(ENV_PREFIX + ENV_GEMINI_API_KEY, "${GEMINI_API_KEY:-}")
    for key in (
        ENV_GOOGLE_API_KEY,
        ENV_GEMINI_API_KEY,
        ENV_GOOGLE_CLOUD_PROJECT,
        ENV_GOOGLE_GENAI_USE_VERTEXAI,
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(cli, "create_server", lambda _service, _research: object())
    monkeypatch.setattr(cli.anyio, "run", lambda *_args, **_kwargs: None)

    with caplog.at_level(logging.INFO, logger="mcp_gemini_search"):
        cli._run("")

    assert os.environ[ENV_PREFIX + ENV_GOOGLE_API_KEY] == "dotenv-key"
    assert ENV_PREFIX + ENV_GEMINI_API_KEY not in os.environ
    assert "dotenv-key" not in caplog.text


@pytest.mark.usefixtures("isolated_environ")
def test_run_starts_on_vertex_with_only_an_adc_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """With no API key anywhere, a credential file is enough to start, and the log names the file, not its content."""
    adc = write_authorized_user_adc(tmp_path / "adc.json", quota_project="quota-project")
    monkeypatch.setenv(ENV_GOOGLE_APPLICATION_CREDENTIALS, str(adc))
    clients: list[genai.Client] = []
    real_client = genai.Client

    def recording_client(**kwargs: Any) -> genai.Client:
        clients.append(real_client(**kwargs))
        return clients[-1]

    monkeypatch.setattr(genai, "Client", recording_client)
    monkeypatch.setattr(cli, "create_server", lambda _service, _research: object())
    monkeypatch.setattr(cli.anyio, "run", lambda *_args, **_kwargs: None)

    with caplog.at_level(logging.INFO, logger="mcp_gemini_search"):
        cli._run("")

    assert len(clients) == 1
    assert clients[0].vertexai is True
    assert clients[0]._api_client.project == "quota-project"
    assert f"vertex ai with application default credentials: {adc}" in caplog.text
    assert "test-refresh-token" not in caplog.text
    assert "test-client-secret" not in caplog.text
