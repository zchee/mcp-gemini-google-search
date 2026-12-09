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

"""Tests for environment-driven configuration loading and client construction."""

import logging
import os
from pathlib import Path
import sys
from typing import TYPE_CHECKING

from google.auth import identity_pool, impersonated_credentials
from google.oauth2 import credentials as user_credentials, service_account
import orjson
import pytest

from mcp_gemini_search.config import (
    DEFAULT_LOCATION,
    DEFAULT_MODEL,
    ENV_CLOUDSDK_CONFIG,
    ENV_CODEX_HOME,
    ENV_GEMINI_API_KEY,
    ENV_GEMINI_DEEP_RESEARCH_AGENT,
    ENV_GEMINI_ENABLE_CODE_EXECUTION,
    ENV_GEMINI_ENABLE_URL_CONTEXT,
    ENV_GEMINI_MODEL,
    ENV_GEMINI_SERVICE_TIER,
    ENV_GOOGLE_API_KEY,
    ENV_GOOGLE_APPLICATION_CREDENTIALS,
    ENV_GOOGLE_CLOUD_LOCATION,
    ENV_GOOGLE_CLOUD_PROJECT,
    ENV_GOOGLE_GENAI_USE_VERTEXAI,
    ENV_PREFIX,
    ServerConfig,
    _first_non_empty,
    _is_enabled,
    _load_adc_file,
    find_adc_file,
    load_codex_env,
    load_config_from_env,
    prune_valueless_env,
)
from tests._helpers import write_authorized_user_adc, write_service_account_adc


if TYPE_CHECKING:
    from collections.abc import Callable


_ADC_FILE = Path("application_default_credentials.json")
"""A stand-in for a found credential file; ``load_config_from_env`` never opens it."""

_ADC = str(_ADC_FILE)

_MISSING_API_KEY = (
    '"GOOGLE_API_KEY" or "GEMINI_API_KEY" (or an "MCP_GEMINI_"-prefixed variant) '
    "environment variable is required when using Google AI Studio"
)
_MISSING_VERTEX_PROJECT = (
    '"GOOGLE_CLOUD_PROJECT" or "MCP_GEMINI_GOOGLE_CLOUD_PROJECT" environment '
    "variable is required when using Google Vertex AI"
)


@pytest.mark.parametrize(
    ("env", "want"),
    [
        (
            {
                ENV_GOOGLE_API_KEY: "google-key",
                ENV_GEMINI_MODEL: "gemini-2.0-flash",
            },
            ServerConfig(model="gemini-2.0-flash", api_key="google-key"),
        ),
        (
            {ENV_GOOGLE_API_KEY: "test-key"},
            ServerConfig(model=DEFAULT_MODEL, api_key="test-key"),
        ),
        (
            {
                ENV_GOOGLE_CLOUD_PROJECT: "project-1",
                ENV_GOOGLE_GENAI_USE_VERTEXAI: "true",
            },
            ServerConfig(
                model=DEFAULT_MODEL,
                vertexai=True,
                project="project-1",
                location=DEFAULT_LOCATION,
            ),
        ),
        (
            {
                ENV_GOOGLE_CLOUD_PROJECT: "project-2",
                ENV_GOOGLE_CLOUD_LOCATION: "asia-northeast1",
                ENV_GOOGLE_GENAI_USE_VERTEXAI: "true",
            },
            ServerConfig(
                model=DEFAULT_MODEL,
                vertexai=True,
                project="project-2",
                location="asia-northeast1",
            ),
        ),
        (
            {
                ENV_GOOGLE_API_KEY: "test-key",
                ENV_GEMINI_ENABLE_URL_CONTEXT: "1",
                ENV_GEMINI_ENABLE_CODE_EXECUTION: "true",
            },
            ServerConfig(
                model=DEFAULT_MODEL,
                api_key="test-key",
                url_context=True,
                code_execution=True,
            ),
        ),
        (
            {
                ENV_GOOGLE_CLOUD_PROJECT: "project-1",
                ENV_GOOGLE_GENAI_USE_VERTEXAI: "true",
                ENV_GEMINI_ENABLE_CODE_EXECUTION: "on",
            },
            ServerConfig(
                model=DEFAULT_MODEL,
                vertexai=True,
                project="project-1",
                location=DEFAULT_LOCATION,
                code_execution=True,
            ),
        ),
        (
            {
                ENV_GOOGLE_API_KEY: "test-key",
                ENV_GEMINI_ENABLE_URL_CONTEXT: "0",
                ENV_GEMINI_ENABLE_CODE_EXECUTION: "off",
            },
            ServerConfig(model=DEFAULT_MODEL, api_key="test-key"),
        ),
        (
            {
                ENV_GOOGLE_API_KEY: "test-key",
                ENV_GEMINI_DEEP_RESEARCH_AGENT: "deep-research-max-preview-04-2026",
            },
            ServerConfig(
                model=DEFAULT_MODEL,
                api_key="test-key",
                deep_research_agent="deep-research-max-preview-04-2026",
            ),
        ),
        (
            {
                ENV_GOOGLE_CLOUD_PROJECT: "project-1",
                ENV_GOOGLE_GENAI_USE_VERTEXAI: "true",
                ENV_GEMINI_DEEP_RESEARCH_AGENT: "deep-research-max-preview-04-2026",
            },
            ServerConfig(
                model=DEFAULT_MODEL,
                vertexai=True,
                project="project-1",
                location=DEFAULT_LOCATION,
                deep_research_agent="deep-research-max-preview-04-2026",
            ),
        ),
        (
            {
                ENV_GOOGLE_API_KEY: "test-key",
                ENV_GEMINI_SERVICE_TIER: "flex",
            },
            ServerConfig(model=DEFAULT_MODEL, api_key="test-key", service_tier="flex"),
        ),
        (
            {
                ENV_GOOGLE_API_KEY: "test-key",
                ENV_GEMINI_SERVICE_TIER: "standard",
            },
            ServerConfig(model=DEFAULT_MODEL, api_key="test-key", service_tier="standard"),
        ),
        (
            {
                ENV_GOOGLE_API_KEY: "test-key",
                ENV_GEMINI_SERVICE_TIER: "priority",
            },
            ServerConfig(model=DEFAULT_MODEL, api_key="test-key", service_tier="priority"),
        ),
        (
            {
                ENV_GOOGLE_API_KEY: "test-key",
                ENV_GEMINI_SERVICE_TIER: " Flex ",
            },
            ServerConfig(model=DEFAULT_MODEL, api_key="test-key", service_tier="flex"),
        ),
        (
            {
                ENV_GOOGLE_CLOUD_PROJECT: "project-1",
                ENV_GOOGLE_GENAI_USE_VERTEXAI: "true",
                ENV_GEMINI_SERVICE_TIER: "priority",
            },
            ServerConfig(
                model=DEFAULT_MODEL,
                vertexai=True,
                project="project-1",
                location=DEFAULT_LOCATION,
                service_tier="priority",
            ),
        ),
        (
            {
                ENV_PREFIX + ENV_GEMINI_API_KEY: "prefixed-key",
                ENV_PREFIX + ENV_GEMINI_MODEL: "gemini-2.0-flash",
            },
            ServerConfig(model="gemini-2.0-flash", api_key="prefixed-key"),
        ),
        (
            {
                ENV_GOOGLE_API_KEY: "google-key",
                ENV_GEMINI_MODEL: "base-model",
                ENV_PREFIX + ENV_GEMINI_MODEL: "prefixed-model",
            },
            ServerConfig(model="prefixed-model", api_key="google-key"),
        ),
        (
            {
                ENV_GOOGLE_API_KEY: "google-key",
                ENV_PREFIX + ENV_GEMINI_API_KEY: "prefixed-key",
            },
            ServerConfig(model=DEFAULT_MODEL, api_key="prefixed-key"),
        ),
        (
            {
                ENV_PREFIX + ENV_GOOGLE_API_KEY: "prefixed-google-key",
                ENV_PREFIX + ENV_GEMINI_API_KEY: "prefixed-gemini-key",
            },
            ServerConfig(model=DEFAULT_MODEL, api_key="prefixed-google-key"),
        ),
        (
            {
                ENV_GOOGLE_API_KEY: "google-key",
                ENV_GEMINI_MODEL: "gemini-2.0-flash",
                ENV_PREFIX + ENV_GEMINI_MODEL: "   ",
            },
            ServerConfig(model="gemini-2.0-flash", api_key="google-key"),
        ),
        (
            {
                ENV_GOOGLE_API_KEY: "google-key",
                ENV_GOOGLE_GENAI_USE_VERTEXAI: "true",
                ENV_PREFIX + ENV_GOOGLE_GENAI_USE_VERTEXAI: "0",
            },
            ServerConfig(model=DEFAULT_MODEL, api_key="google-key"),
        ),
        (
            {
                ENV_PREFIX + ENV_GOOGLE_GENAI_USE_VERTEXAI: "true",
                ENV_PREFIX + ENV_GOOGLE_CLOUD_PROJECT: "prefixed-project",
                ENV_PREFIX + ENV_GOOGLE_CLOUD_LOCATION: "asia-northeast1",
            },
            ServerConfig(
                model=DEFAULT_MODEL,
                vertexai=True,
                project="prefixed-project",
                location="asia-northeast1",
            ),
        ),
        (
            {
                ENV_GOOGLE_API_KEY: "google-key",
                ENV_GEMINI_SERVICE_TIER: "standard",
                ENV_PREFIX + ENV_GEMINI_SERVICE_TIER: "priority",
            },
            ServerConfig(model=DEFAULT_MODEL, api_key="google-key", service_tier="priority"),
        ),
    ],
    ids=[
        "google api key",
        "gemini api key fallback and custom model",
        "vertex provider compatibility env",
        "vertex native go sdk env fallback",
        "optional tools enabled",
        "vertex optional code execution",
        "optional tools falsy values stay disabled",
        "ai studio deep research max agent",
        "vertex deep research max agent",
        "service tier flex",
        "service tier standard",
        "service tier priority",
        "service tier whitespace and case normalized",
        "vertex service tier priority",
        "prefixed-only configuration",
        "prefixed model overrides base model",
        "prefixed gemini key beats unprefixed google key",
        "prefixed google key beats prefixed gemini key",
        "blank prefixed value falls back to base",
        "prefixed falsy vertex switch overrides base truthy",
        "prefixed vertex configuration",
        "prefixed service tier overrides base",
    ],
)
def test_load_config_from_env(env: dict[str, str], want: ServerConfig) -> None:
    """Each supported environment combination resolves to the expected ServerConfig."""

    def getenv(key: str) -> str:
        return env.get(key, "")

    assert load_config_from_env(getenv) == want


@pytest.mark.parametrize(
    ("env", "want_err"),
    [
        (
            {},
            _MISSING_API_KEY + ", and no Application Default Credentials file was found for Vertex AI",
        ),
        (
            {ENV_GOOGLE_GENAI_USE_VERTEXAI: "false"},
            _MISSING_API_KEY,
        ),
        (
            {ENV_GOOGLE_GENAI_USE_VERTEXAI: "true"},
            _MISSING_VERTEX_PROJECT,
        ),
        (
            {ENV_GOOGLE_API_KEY: "test-key", ENV_GEMINI_SERVICE_TIER: "turbo"},
            '"GEMINI_SERVICE_TIER" must be one of "flex", "standard", "priority" (or unset); got \'turbo\'',
        ),
        (
            {ENV_GOOGLE_API_KEY: "test-key", ENV_PREFIX + ENV_GEMINI_SERVICE_TIER: "turbo"},
            '"MCP_GEMINI_GEMINI_SERVICE_TIER" must be one of "flex", "standard", "priority" (or unset); got \'turbo\'',
        ),
        (
            {ENV_PREFIX + ENV_GOOGLE_GENAI_USE_VERTEXAI: "true"},
            _MISSING_VERTEX_PROJECT,
        ),
    ],
    ids=[
        "missing api key",
        "missing api key with vertex switched off",
        "missing vertex project",
        "invalid service tier",
        "invalid prefixed service tier names prefixed variable",
        "prefixed vertex switch missing project",
    ],
)
def test_load_config_from_env_errors(env: dict[str, str], want_err: str) -> None:
    """Missing required variables raise ValueError with the Go-identical message."""

    def getenv(key: str) -> str:
        return env.get(key, "")

    with pytest.raises(ValueError) as exc_info:  # ruff: ignore[pytest-raises-too-broad]
        load_config_from_env(getenv)
    assert str(exc_info.value) == want_err


@pytest.mark.parametrize(
    ("env", "want"),
    [
        (
            {},
            ServerConfig(model=DEFAULT_MODEL, vertexai=True, location=DEFAULT_LOCATION, credentials_file=_ADC),
        ),
        (
            {ENV_GOOGLE_GENAI_USE_VERTEXAI: "  "},
            ServerConfig(model=DEFAULT_MODEL, vertexai=True, location=DEFAULT_LOCATION, credentials_file=_ADC),
        ),
        (
            {ENV_GOOGLE_CLOUD_PROJECT: "project-1", ENV_GOOGLE_CLOUD_LOCATION: "us-central1"},
            ServerConfig(
                model=DEFAULT_MODEL,
                vertexai=True,
                project="project-1",
                location="us-central1",
                credentials_file=_ADC,
            ),
        ),
        (
            {ENV_PREFIX + ENV_GOOGLE_CLOUD_PROJECT: "prefixed-project", ENV_GOOGLE_CLOUD_PROJECT: "project-1"},
            ServerConfig(
                model=DEFAULT_MODEL,
                vertexai=True,
                project="prefixed-project",
                location=DEFAULT_LOCATION,
                credentials_file=_ADC,
            ),
        ),
        (
            {ENV_GEMINI_API_KEY: "test-key"},
            ServerConfig(model=DEFAULT_MODEL, api_key="test-key"),
        ),
        (
            {ENV_PREFIX + ENV_GEMINI_API_KEY: "prefixed-key", ENV_GOOGLE_CLOUD_PROJECT: "project-1"},
            ServerConfig(model=DEFAULT_MODEL, api_key="prefixed-key"),
        ),
        (
            {ENV_GOOGLE_GENAI_USE_VERTEXAI: "true"},
            ServerConfig(model=DEFAULT_MODEL, vertexai=True, location=DEFAULT_LOCATION, credentials_file=_ADC),
        ),
        (
            {ENV_GOOGLE_GENAI_USE_VERTEXAI: "true", ENV_GEMINI_API_KEY: "test-key"},
            ServerConfig(model=DEFAULT_MODEL, vertexai=True, location=DEFAULT_LOCATION, credentials_file=_ADC),
        ),
        (
            {ENV_PREFIX + ENV_GOOGLE_GENAI_USE_VERTEXAI: "true", ENV_GOOGLE_GENAI_USE_VERTEXAI: "false"},
            ServerConfig(model=DEFAULT_MODEL, vertexai=True, location=DEFAULT_LOCATION, credentials_file=_ADC),
        ),
        (
            {ENV_GOOGLE_GENAI_USE_VERTEXAI: "false", ENV_GEMINI_API_KEY: "test-key"},
            ServerConfig(model=DEFAULT_MODEL, api_key="test-key"),
        ),
        (
            {ENV_GEMINI_MODEL: "gemini-2.0-flash", ENV_GEMINI_ENABLE_URL_CONTEXT: "1", ENV_GEMINI_SERVICE_TIER: "flex"},
            ServerConfig(
                model="gemini-2.0-flash",
                vertexai=True,
                location=DEFAULT_LOCATION,
                url_context=True,
                service_tier="flex",
                credentials_file=_ADC,
            ),
        ),
    ],
    ids=[
        "credential file alone selects vertex and leaves the project to the credentials",
        "blank vertex switch counts as unset",
        "project and location from the environment",
        "prefixed project beats base project",
        "api key beats the credential file",
        "prefixed api key beats the credential file even with a project set",
        "vertex switch no longer needs a project",
        "vertex switch beats an api key",
        "prefixed truthy vertex switch beats base falsy",
        "falsy vertex switch with an api key stays on ai studio",
        "other settings carry over to the credential file configuration",
    ],
)
def test_load_config_from_env_with_adc_file(env: dict[str, str], want: ServerConfig) -> None:
    """A found credential file selects Vertex AI only when no API key is configured."""
    assert load_config_from_env(env.get, _ADC_FILE) == want


@pytest.mark.parametrize(
    ("env", "switch_var"),
    [
        ({ENV_GOOGLE_GENAI_USE_VERTEXAI: "false"}, ENV_GOOGLE_GENAI_USE_VERTEXAI),
        ({ENV_GOOGLE_GENAI_USE_VERTEXAI: "0"}, ENV_GOOGLE_GENAI_USE_VERTEXAI),
        ({ENV_GOOGLE_GENAI_USE_VERTEXAI: "off"}, ENV_GOOGLE_GENAI_USE_VERTEXAI),
        ({ENV_GOOGLE_GENAI_USE_VERTEXAI: "no"}, ENV_GOOGLE_GENAI_USE_VERTEXAI),
        ({ENV_PREFIX + ENV_GOOGLE_GENAI_USE_VERTEXAI: "false"}, ENV_PREFIX + ENV_GOOGLE_GENAI_USE_VERTEXAI),
        (
            {ENV_PREFIX + ENV_GOOGLE_GENAI_USE_VERTEXAI: "false", ENV_GOOGLE_GENAI_USE_VERTEXAI: "true"},
            ENV_PREFIX + ENV_GOOGLE_GENAI_USE_VERTEXAI,
        ),
    ],
    ids=["false", "0", "off", "no", "prefixed false", "prefixed false beats base true"],
)
def test_load_config_from_env_falsy_vertex_switch_blocks_adc_file(env: dict[str, str], switch_var: str) -> None:
    """An explicit refusal of Vertex AI is honored, and the error says which variable kept the file from being used."""
    with pytest.raises(ValueError) as exc_info:  # ruff: ignore[pytest-raises-too-broad]
        load_config_from_env(env.get, _ADC_FILE)
    assert str(exc_info.value) == (
        f'{_MISSING_API_KEY}, and "{switch_var}" refuses Vertex AI, so the credential file {_ADC} was not used'
    )


def test_load_config_from_env_names_a_dangling_explicit_credentials_path() -> None:
    """A GOOGLE_APPLICATION_CREDENTIALS that names no file is called out instead of reported as "nothing found"."""
    env = {ENV_GOOGLE_APPLICATION_CREDENTIALS: "/missing/key.json"}

    with pytest.raises(ValueError) as exc_info:  # ruff: ignore[pytest-raises-too-broad]
        load_config_from_env(env.get)
    assert str(exc_info.value) == (
        f'{_MISSING_API_KEY}, and "GOOGLE_APPLICATION_CREDENTIALS" does not name a file to use for Vertex AI: '
        "'/missing/key.json'"
    )


@pytest.mark.parametrize(
    "env",
    [
        {ENV_GOOGLE_GENAI_USE_VERTEXAI: "true", ENV_GOOGLE_APPLICATION_CREDENTIALS: "/missing/key.json"},
        {
            ENV_GOOGLE_GENAI_USE_VERTEXAI: "true",
            ENV_GOOGLE_CLOUD_PROJECT: "project-1",
            ENV_GOOGLE_APPLICATION_CREDENTIALS: "/missing/key.json",
        },
    ],
    ids=["without a project", "with a project"],
)
def test_load_config_from_env_vertex_switch_rejects_a_dangling_explicit_credentials_path(env: dict[str, str]) -> None:
    """Vertex AI with a GOOGLE_APPLICATION_CREDENTIALS that names no file stops at startup, not on the first search."""
    with pytest.raises(ValueError) as exc_info:  # ruff: ignore[pytest-raises-too-broad]
        load_config_from_env(env.get)
    assert str(exc_info.value) == (
        "\"GOOGLE_APPLICATION_CREDENTIALS\" does not name a file to use for Vertex AI: '/missing/key.json'"
    )


def test_load_config_from_env_tolerates_none_lookups() -> None:
    """os.getenv-style lookups returning None for missing keys resolve defaults."""
    env = {ENV_GOOGLE_API_KEY: "test-key"}

    config = load_config_from_env(env.get)

    assert config == ServerConfig(model=DEFAULT_MODEL, api_key="test-key")


def test_server_config_new_client_rejects_mutually_exclusive_settings() -> None:
    """google-genai rejects an API key combined with a Vertex project."""
    cfg = ServerConfig(model=DEFAULT_MODEL, api_key="test-key", project="project-1")
    with pytest.raises(ValueError, match="project/location"):
        cfg.new_client()


def test_first_non_empty() -> None:
    """The first non-blank value wins after trimming."""
    assert _first_non_empty("", "  ", "value", "other") == "value"


@pytest.mark.parametrize("value", ["1", "true", "TRUE", " yes ", "on"])
def test_is_enabled_truthy(value: str) -> None:
    """Truthy spellings enable the Vertex switch."""
    assert _is_enabled(value) is True


@pytest.mark.parametrize("value", ["", "0", "false", "off"])
def test_is_enabled_falsy(value: str) -> None:
    """Falsy spellings leave the Vertex switch disabled."""
    assert _is_enabled(value) is False


def test_new_client_resolves_gemini_backend_ignoring_vertex_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit backend bool blocks the SDK env re-derivation."""
    monkeypatch.delenv(ENV_GOOGLE_API_KEY, raising=False)
    monkeypatch.delenv(ENV_GOOGLE_GENAI_USE_VERTEXAI, raising=False)
    monkeypatch.delenv(ENV_GOOGLE_CLOUD_PROJECT, raising=False)
    monkeypatch.setenv(ENV_GEMINI_API_KEY, "gemini-key")
    monkeypatch.setenv("GOOGLE_GENAI_USE_ENTERPRISE", "true")

    config = load_config_from_env(os.getenv)
    assert config.vertexai is False

    client = config.new_client()
    assert client.vertexai is False


def test_new_client_vertex_config_resolves_vertex_backend() -> None:
    """A Vertex ServerConfig resolves to the Vertex backend."""
    config = ServerConfig(
        model=DEFAULT_MODEL,
        vertexai=True,
        project="project-1",
        location=DEFAULT_LOCATION,
    )
    client = config.new_client()
    assert client.vertexai is True


@pytest.mark.usefixtures("isolated_environ")
def test_find_adc_file_prefers_explicit_credentials_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GOOGLE_APPLICATION_CREDENTIALS outranks the gcloud directory, as it does in google-auth."""
    explicit = write_authorized_user_adc(tmp_path / "explicit" / "key.json")
    write_authorized_user_adc(tmp_path / "gcloud" / "application_default_credentials.json")
    monkeypatch.setenv(ENV_CLOUDSDK_CONFIG, str(tmp_path / "gcloud"))
    monkeypatch.setenv(ENV_GOOGLE_APPLICATION_CREDENTIALS, str(explicit))

    assert find_adc_file() == explicit


@pytest.mark.usefixtures("isolated_environ")
def test_find_adc_file_missing_explicit_path_does_not_fall_back(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """google-auth fails on a dangling explicit path instead of trying gcloud's file, so neither is reported."""
    write_authorized_user_adc(tmp_path / "gcloud" / "application_default_credentials.json")
    monkeypatch.setenv(ENV_CLOUDSDK_CONFIG, str(tmp_path / "gcloud"))
    monkeypatch.setenv(ENV_GOOGLE_APPLICATION_CREDENTIALS, str(tmp_path / "missing.json"))

    assert find_adc_file() is None


@pytest.mark.usefixtures("isolated_environ")
def test_find_adc_file_reads_cloudsdk_config_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A relocated gcloud configuration directory is searched for the well-known file name."""
    adc = write_authorized_user_adc(tmp_path / "application_default_credentials.json")
    monkeypatch.setenv(ENV_CLOUDSDK_CONFIG, str(tmp_path))

    assert find_adc_file() == adc


@pytest.mark.skipif(sys.platform == "win32", reason="Windows keeps the gcloud directory under %APPDATA%")
@pytest.mark.usefixtures("isolated_environ")
def test_find_adc_file_defaults_to_home_config_gcloud(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without overrides the file gcloud writes under ~/.config/gcloud is found."""
    adc = write_authorized_user_adc(tmp_path / ".config" / "gcloud" / "application_default_credentials.json")
    monkeypatch.delenv(ENV_CLOUDSDK_CONFIG)
    monkeypatch.setenv("HOME", str(tmp_path))

    assert find_adc_file() == adc


@pytest.mark.usefixtures("isolated_environ")
def test_find_adc_file_ignores_a_directory_with_the_file_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only a regular file counts; a directory of that name is not a credential."""
    (tmp_path / "application_default_credentials.json").mkdir()
    monkeypatch.setenv(ENV_CLOUDSDK_CONFIG, str(tmp_path))

    assert find_adc_file() is None


def test_find_adc_file_returns_none_without_any_file() -> None:
    """The suite-wide isolation leaves no credential file to find."""
    assert find_adc_file() is None


@pytest.mark.usefixtures("isolated_environ")
def test_new_client_takes_project_from_gcloud_login_quota_project(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The file gcloud writes, found in its own directory with no project configured, is enough on its own.

    A gcloud login file names only a quota project, which becomes the Vertex
    AI project. ``PATH`` is emptied to show that no ``gcloud`` executable is
    consulted for it.
    """
    write_authorized_user_adc(tmp_path / "application_default_credentials.json", quota_project="quota-project")
    monkeypatch.setenv(ENV_CLOUDSDK_CONFIG, str(tmp_path))
    monkeypatch.setenv("PATH", "")

    config = load_config_from_env(os.getenv, find_adc_file())
    client = config.new_client()

    assert client.vertexai is True
    assert client._api_client.project == "quota-project"
    assert client._api_client.location == DEFAULT_LOCATION
    assert client._api_client.api_key is None
    credentials = client._api_client._credentials
    assert isinstance(credentials, user_credentials.Credentials)
    assert credentials.refresh_token == "test-refresh-token"


@pytest.mark.usefixtures("isolated_environ")
def test_new_client_quota_project_variable_overrides_the_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """google-auth lets GOOGLE_CLOUD_QUOTA_PROJECT replace the quota project stored in the file."""
    adc = write_authorized_user_adc(tmp_path / "adc.json", quota_project="quota-project")
    monkeypatch.setenv(ENV_GOOGLE_APPLICATION_CREDENTIALS, str(adc))
    monkeypatch.setenv("GOOGLE_CLOUD_QUOTA_PROJECT", "env-quota-project")

    client = load_config_from_env(os.getenv, find_adc_file()).new_client()

    assert client._api_client.project == "env-quota-project"


@pytest.mark.usefixtures("isolated_environ")
def test_new_client_takes_project_from_service_account_adc(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A service account key carries its own project, and is scoped for the Cloud APIs it will call."""
    adc = write_service_account_adc(tmp_path / "sa.json", project_id="sa-project")
    monkeypatch.setenv(ENV_GOOGLE_APPLICATION_CREDENTIALS, str(adc))

    config = load_config_from_env(os.getenv, find_adc_file())
    client = config.new_client()

    assert client.vertexai is True
    assert client._api_client.project == "sa-project"
    credentials = client._api_client._credentials
    assert isinstance(credentials, service_account.Credentials)
    assert credentials.service_account_email == "test@sa-project.iam.gserviceaccount.com"
    assert list(credentials.scopes) == ["https://www.googleapis.com/auth/cloud-platform"]


@pytest.mark.parametrize("switch", [None, "true"], ids=["file selected vertex", "vertex switch set"])
@pytest.mark.usefixtures("isolated_environ")
def test_new_client_environment_project_beats_adc_project(
    switch: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A configured project wins over the file's, and the client still authenticates with that file."""
    adc = write_authorized_user_adc(tmp_path / "adc.json", quota_project="quota-project")
    monkeypatch.setenv(ENV_GOOGLE_APPLICATION_CREDENTIALS, str(adc))
    monkeypatch.setenv(ENV_PREFIX + ENV_GOOGLE_CLOUD_PROJECT, "env-project")
    if switch is not None:
        monkeypatch.setenv(ENV_GOOGLE_GENAI_USE_VERTEXAI, switch)

    config = load_config_from_env(os.getenv, find_adc_file())
    client = config.new_client()

    assert client.vertexai is True
    assert client._api_client.project == "env-project"
    credentials = client._api_client._credentials
    assert isinstance(credentials, user_credentials.Credentials)
    assert credentials.refresh_token == "test-refresh-token"


def test_new_client_vertex_without_a_credential_file_leaves_credentials_to_the_sdk() -> None:
    """With no file found, nothing is loaded up front; the SDK resolves credentials on the first request."""
    config = ServerConfig(model=DEFAULT_MODEL, vertexai=True, project="project-1", location=DEFAULT_LOCATION)

    client = config.new_client()

    assert client._api_client.project == "project-1"
    assert client._api_client._credentials is None


@pytest.mark.usefixtures("isolated_environ")
def test_new_client_logs_the_billed_project_and_where_it_came_from(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The project that will be billed is written to the log, since a quota project is easy to overlook."""
    adc = write_authorized_user_adc(tmp_path / "adc.json", quota_project="quota-project")
    monkeypatch.setenv(ENV_GOOGLE_APPLICATION_CREDENTIALS, str(adc))

    with caplog.at_level(logging.INFO, logger="mcp_gemini_search"):
        load_config_from_env(os.getenv, find_adc_file()).new_client()

    assert (
        "vertex ai project quota-project, from the quota project of the credentials; quota project quota-project"
        in caplog.text
    )
    assert "test-refresh-token" not in caplog.text


@pytest.mark.usefixtures("isolated_environ")
def test_new_client_adc_without_any_project_names_the_variable_to_set(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A credential file that names no project fails at startup with the variable that fixes it."""
    adc = write_authorized_user_adc(tmp_path / "adc.json")
    monkeypatch.setenv(ENV_GOOGLE_APPLICATION_CREDENTIALS, str(adc))

    config = load_config_from_env(os.getenv, find_adc_file())
    with pytest.raises(ValueError) as exc_info:  # ruff: ignore[pytest-raises-too-broad]
        config.new_client()
    assert str(exc_info.value) == f"{_MISSING_VERTEX_PROJECT}: {adc} names no project"


def _write_text(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


_NOT_USABLE = "load Application Default Credentials: {path} does not hold usable credentials ({error})"


@pytest.mark.parametrize(
    ("write", "want"),
    [
        (
            lambda path: _write_text(path, '{"refresh_token": "leaked-secret"'),
            "load Application Default Credentials: {path} is not valid JSON",
        ),
        (
            lambda path: _write_text(path, '["leaked-secret"]'),
            "load Application Default Credentials: {path} does not hold a JSON object",
        ),
        (
            lambda path: write_service_account_adc(path, "sa-project", private_key=["leaked-secret"]),
            _NOT_USABLE.replace("{error}", "DefaultCredentialsError"),
        ),
        (
            lambda path: write_service_account_adc(path, "sa-project", private_key="leaked-secret"),
            _NOT_USABLE.replace("{error}", "DefaultCredentialsError"),
        ),
        (
            lambda path: _write_text(path, '{"type": "authorized_user", "client_secret": "leaked-secret"}'),
            _NOT_USABLE.replace("{error}", "DefaultCredentialsError"),
        ),
        (
            lambda path: _write_text(path, '{"type": {"private_key": "leaked-secret"}}'),
            _NOT_USABLE.replace("{error}", "DefaultCredentialsError"),
        ),
        (
            lambda path: _write_text(path, '{"type": "leaked-secret"}'),
            _NOT_USABLE.replace("{error}", "DefaultCredentialsError"),
        ),
    ],
    ids=[
        "truncated json",
        "json array instead of an object",
        "private key given as a list",
        "private key that is not a pem",
        "login file missing its fields",
        "type given as an object",
        "unknown type",
    ],
)
@pytest.mark.usefixtures("isolated_environ")
def test_new_client_broken_adc_file_is_reported_without_its_content(
    write: Callable[[Path], Path],
    want: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A broken credential file fails at startup, and nothing the file holds reaches the message, its chain or the log.

    google-auth quotes malformed fields in its own messages and in the cause
    it attaches -- a private key given as a list and an unknown ``type`` are
    both echoed whole -- so the message is built from the file path alone and
    the original exception is not chained in any form.
    """
    adc = write(tmp_path / "adc.json")
    monkeypatch.setenv(ENV_GOOGLE_APPLICATION_CREDENTIALS, str(adc))

    config = load_config_from_env(os.getenv, find_adc_file())
    with caplog.at_level(logging.DEBUG), pytest.raises(ValueError) as exc_info:  # ruff: ignore[pytest-raises-too-broad]
        config.new_client()

    assert str(exc_info.value) == want.format(path=adc)
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__context__ is None
    assert "leaked-secret" not in caplog.text


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root bypasses file permission bits")
@pytest.mark.usefixtures("isolated_environ")
def test_new_client_unreadable_adc_file_reports_the_os_reason(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A credential file the server may not read is reported with the path and the operating system's reason."""
    adc = write_authorized_user_adc(tmp_path / "adc.json", quota_project="quota-project")
    adc.chmod(0o000)
    monkeypatch.setenv(ENV_GOOGLE_APPLICATION_CREDENTIALS, str(adc))

    config = load_config_from_env(os.getenv, find_adc_file())
    with pytest.raises(ValueError) as exc_info:  # ruff: ignore[pytest-raises-too-broad]
        config.new_client()
    assert str(exc_info.value) == f"load Application Default Credentials: cannot read {adc} (Permission denied)"


@pytest.mark.parametrize(
    "write",
    [
        lambda path: _write_text(
            path,
            '{"type": "authorized_user", "client_id": "id", "client_secret": "secret", "refresh_token": "token",'
            ' "quota_project_id": ["leaked-secret"]}',
        ),
        lambda path: _write_text(
            path,
            '{"type": "authorized_user", "client_id": "id", "client_secret": "secret", "refresh_token": "token",'
            ' "quota_project_id": 42}',
        ),
        lambda path: write_authorized_user_adc(path, quota_project="   "),
    ],
    ids=["quota project given as a list", "quota project given as a number", "blank quota project"],
)
@pytest.mark.usefixtures("isolated_environ")
def test_new_client_ignores_a_project_field_that_is_not_a_name(
    write: Callable[[Path], Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A project field holding anything but a non-blank string counts as absent, and is never logged or sent on."""
    adc = write(tmp_path / "adc.json")
    monkeypatch.setenv(ENV_GOOGLE_APPLICATION_CREDENTIALS, str(adc))

    config = load_config_from_env(os.getenv, find_adc_file())
    with caplog.at_level(logging.DEBUG), pytest.raises(ValueError) as exc_info:  # ruff: ignore[pytest-raises-too-broad]
        config.new_client()

    assert str(exc_info.value) == f"{_MISSING_VERTEX_PROJECT}: {adc} names no project"
    assert "leaked-secret" not in caplog.text


@pytest.mark.usefixtures("isolated_environ")
def test_new_client_ignores_a_service_account_project_that_is_not_a_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A service account key whose project field is a list does not start the server on a nonsense project."""
    adc = write_service_account_adc(tmp_path / "sa.json", project_id="sa-project")
    info = orjson.loads(adc.read_bytes())
    info["project_id"] = ["sa-project"]
    adc.write_bytes(orjson.dumps(info))
    monkeypatch.setenv(ENV_GOOGLE_APPLICATION_CREDENTIALS, str(adc))

    config = load_config_from_env(os.getenv, find_adc_file())
    with pytest.raises(ValueError, match="names no project"):
        config.new_client()


_LOGIN_FILE_WITH_QUOTA_PROJECT = (
    '{{"type": "authorized_user", "client_id": "id", "client_secret": "secret", "refresh_token": "token",'
    ' "quota_project_id": {quota_project}}}'
)


@pytest.mark.parametrize(
    "quota_project",
    ['["leaked-secret"]', '{"private_key": "leaked-secret"}', "42", '"  "', '"leaked\\nsecret"'],
    ids=["list", "object", "number", "blank", "text that is not a project name"],
)
@pytest.mark.usefixtures("isolated_environ")
def test_new_client_drops_an_unusable_quota_project_from_the_credentials(
    quota_project: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """With a project configured, an unusable quota project in the file must not travel on inside the credentials.

    The SDK reads the quota project off the credentials when the Interactions
    client is built, and quotes a value it rejects in its own error. Building
    that client here is what the server does right after ``new_client``.
    """
    adc = _write_text(tmp_path / "adc.json", _LOGIN_FILE_WITH_QUOTA_PROJECT.format(quota_project=quota_project))
    monkeypatch.setenv(ENV_GOOGLE_APPLICATION_CREDENTIALS, str(adc))
    monkeypatch.setenv(ENV_GOOGLE_CLOUD_PROJECT, "project-1")
    monkeypatch.delenv("GOOGLE_GENAI_USER_PROJECT", raising=False)

    with caplog.at_level(logging.DEBUG):
        client = load_config_from_env(os.getenv, find_adc_file()).new_client()
        interactions = client.aio.interactions

    assert client._api_client.project == "project-1"
    assert client._api_client._credentials is not None
    assert client._api_client._credentials.quota_project_id is None
    assert interactions.sdk_configuration.globals.user_project is None
    assert "leaked" not in caplog.text
    assert "quota project none" in caplog.text


@pytest.mark.usefixtures("isolated_environ")
def test_new_client_drops_a_blank_quota_project_variable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A blank GOOGLE_CLOUD_QUOTA_PROJECT, which google-auth would apply as given, is not sent as a header value."""
    adc = write_authorized_user_adc(tmp_path / "adc.json", quota_project="quota-project")
    monkeypatch.setenv(ENV_GOOGLE_APPLICATION_CREDENTIALS, str(adc))
    monkeypatch.setenv(ENV_GOOGLE_CLOUD_PROJECT, "project-1")
    monkeypatch.setenv("GOOGLE_CLOUD_QUOTA_PROJECT", "  ")
    monkeypatch.delenv("GOOGLE_GENAI_USER_PROJECT", raising=False)

    client = load_config_from_env(os.getenv, find_adc_file()).new_client()

    assert client.aio.interactions.sdk_configuration.globals.user_project is None


_IMPERSONATION_URL = (
    "https://iamcredentials.googleapis.com/v1/projects/-/serviceAccounts/"
    "test@sa-project.iam.gserviceaccount.com:generateAccessToken"
)


@pytest.mark.parametrize("source_type", ["authorized_user", "external_account_authorized_user"])
@pytest.mark.parametrize(
    "quota_project",
    [["leaked-secret"], {"private_key": "leaked-secret"}, 42, "leaked\nsecret"],
    ids=["list", "object", "number", "text that is not a project name"],
)
def test_load_adc_file_cleans_the_quota_project_of_impersonation_source_credentials(
    source_type: str,
    quota_project: object,
    tmp_path: Path,
) -> None:
    """An impersonated service account file carries a second quota project, on the credentials it impersonates with.

    google-auth copies that one into a header of the token request it makes
    for the first tool call, and the transport quotes a value it rejects, so
    it must be gone before the credentials are built.
    """
    source: dict[str, object] = {
        "type": source_type,
        "client_id": "id",
        "client_secret": "secret",
        "refresh_token": "token",
        "quota_project_id": quota_project,
    }
    if source_type == "external_account_authorized_user":
        source |= {
            "audience": "//iam.googleapis.com/locations/global/workforcePools/pool/providers/provider",
            "token_url": "https://sts.googleapis.com/v1/oauthtoken",
            "token_info_url": "https://sts.googleapis.com/v1/introspect",
        }
    info = {
        "type": "impersonated_service_account",
        "service_account_impersonation_url": _IMPERSONATION_URL,
        "delegates": [],
        "source_credentials": source,
        "quota_project_id": quota_project,
    }
    adc = tmp_path / "adc.json"
    adc.write_bytes(orjson.dumps(info))

    credentials, _ = _load_adc_file(str(adc))

    assert isinstance(credentials, impersonated_credentials.Credentials)
    assert credentials.quota_project_id is None
    assert credentials._source_credentials.quota_project_id is None


def test_load_adc_file_keeps_a_usable_quota_project_of_impersonation_source_credentials(tmp_path: Path) -> None:
    """Cleaning leaves real quota projects alone, at both levels of an impersonated service account file."""
    info = {
        "type": "impersonated_service_account",
        "service_account_impersonation_url": _IMPERSONATION_URL,
        "delegates": [],
        "source_credentials": {
            "type": "authorized_user",
            "client_id": "id",
            "client_secret": "secret",
            "refresh_token": "token",
            "quota_project_id": " source-quota ",
        },
        "quota_project_id": "outer-quota",
    }
    adc = tmp_path / "adc.json"
    adc.write_bytes(orjson.dumps(info))

    credentials, _ = _load_adc_file(str(adc))

    assert isinstance(credentials, impersonated_credentials.Credentials)
    assert credentials.quota_project_id == "outer-quota"
    assert credentials._source_credentials.quota_project_id == "source-quota"


@pytest.mark.skipif(not Path("/dev/fd").is_dir(), reason="needs /dev/fd to count open descriptors")
def test_load_adc_file_closes_the_descriptor_when_the_path_is_a_directory(tmp_path: Path) -> None:
    """A directory at the credential path is refused, and refusing it many times leaks no descriptor."""
    before = len(list(Path("/dev/fd").iterdir()))

    for _ in range(50):
        with pytest.raises(ValueError, match="not a regular file"):
            _load_adc_file(str(tmp_path))

    assert len(list(Path("/dev/fd").iterdir())) == before


def test_load_adc_file_accepts_a_utf8_byte_order_mark(tmp_path: Path) -> None:
    """A credential file saved with a byte order mark, as some Windows editors do, still loads."""
    adc = write_authorized_user_adc(tmp_path / "adc.json", quota_project="quota-project")
    adc.write_bytes(b"\xef\xbb\xbf" + adc.read_bytes())

    credentials, project = _load_adc_file(str(adc))

    assert isinstance(credentials, user_credentials.Credentials)
    assert credentials.quota_project_id == "quota-project"
    assert project == ""


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="FIFOs are POSIX only")
def test_load_adc_file_does_not_block_on_a_fifo(tmp_path: Path) -> None:
    """A FIFO at the credential path is refused at once instead of hanging startup waiting for a writer."""
    fifo = tmp_path / "adc.json"
    os.mkfifo(fifo)

    with pytest.raises(ValueError) as exc_info:  # ruff: ignore[pytest-raises-too-broad]
        _load_adc_file(str(fifo))
    assert str(exc_info.value) == f"load Application Default Credentials: cannot read {fifo} (not a regular file)"


def test_load_adc_file_refuses_a_file_too_large_to_be_credentials(tmp_path: Path) -> None:
    """A path that names some large file is refused by size before any of it is read into memory."""
    big = tmp_path / "adc.json"
    with big.open("wb") as stream:
        stream.truncate((1 << 20) + 1)

    with pytest.raises(ValueError) as exc_info:  # ruff: ignore[pytest-raises-too-broad]
        _load_adc_file(str(big))
    assert str(exc_info.value) == (
        f"load Application Default Credentials: cannot read {big} (larger than 1048576 bytes)"
    )


def _write_workload_identity_adc(path: Path) -> Path:
    """Write a workload identity file whose token source is a closed local port.

    The audience carries a project number, which is what makes google-auth
    look the project up over the network when it is asked to.
    """
    info = {
        "type": "external_account",
        "audience": "//iam.googleapis.com/projects/123456/locations/global/workloadIdentityPools/pool/providers/p",
        "subject_token_type": "urn:ietf:params:oauth:token-type:jwt",
        "token_url": "https://sts.googleapis.com/v1/token",
        "credential_source": {"url": "http://127.0.0.1:9/subject-token"},
    }
    path.write_bytes(orjson.dumps(info))
    return path


@pytest.mark.usefixtures("isolated_environ")
def test_new_client_loads_a_workload_identity_file_without_touching_the_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Loading a workload identity file fetches no token: its token source is unreachable, yet the client builds."""
    adc = _write_workload_identity_adc(tmp_path / "wif.json")
    monkeypatch.setenv(ENV_GOOGLE_APPLICATION_CREDENTIALS, str(adc))
    monkeypatch.setenv(ENV_GOOGLE_CLOUD_PROJECT, "project-1")

    client = load_config_from_env(os.getenv, find_adc_file()).new_client()

    assert client._api_client.project == "project-1"
    credentials = client._api_client._credentials
    assert isinstance(credentials, identity_pool.Credentials)
    assert list(credentials.scopes) == ["https://www.googleapis.com/auth/cloud-platform"]


@pytest.mark.usefixtures("isolated_environ")
def test_new_client_workload_identity_file_needs_a_configured_project(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The project of a workload identity file is not looked up over the network, so it has to be configured."""
    adc = _write_workload_identity_adc(tmp_path / "wif.json")
    monkeypatch.setenv(ENV_GOOGLE_APPLICATION_CREDENTIALS, str(adc))

    config = load_config_from_env(os.getenv, find_adc_file())
    with pytest.raises(ValueError) as exc_info:  # ruff: ignore[pytest-raises-too-broad]
        config.new_client()
    assert str(exc_info.value) == f"{_MISSING_VERTEX_PROJECT}: {adc} names no project"


@pytest.mark.parametrize(
    ("quota_project", "want"),
    [("quota-project", "quota-project"), ("", None)],
    ids=["quota project in the file", "no quota project"],
)
@pytest.mark.usefixtures("isolated_environ")
def test_new_client_sends_the_quota_project_on_interactions_requests(
    quota_project: str,
    want: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The credentials' quota project becomes ``x-goog-user-project`` on Interactions API requests.

    It is separate from the Vertex AI project in the request path: quota and
    billing go to the quota project even when another project is configured.
    """
    adc = write_authorized_user_adc(tmp_path / "adc.json", quota_project=quota_project)
    monkeypatch.setenv(ENV_GOOGLE_APPLICATION_CREDENTIALS, str(adc))
    monkeypatch.setenv(ENV_GOOGLE_CLOUD_PROJECT, "project-1")
    monkeypatch.delenv("GOOGLE_GENAI_USER_PROJECT", raising=False)

    client = load_config_from_env(os.getenv, find_adc_file()).new_client()

    assert client._api_client.project == "project-1"
    assert client.aio.interactions.sdk_configuration.globals.user_project == want


@pytest.mark.parametrize(
    "name", [ENV_GOOGLE_APPLICATION_CREDENTIALS, ENV_CLOUDSDK_CONFIG, "GOOGLE_CLOUD_QUOTA_PROJECT"]
)
@pytest.mark.parametrize(
    "value", ["", "  ", "${GOOGLE_APPLICATION_CREDENTIALS:-}"], ids=["empty", "blank", "unexpanded"]
)
@pytest.mark.usefixtures("isolated_environ")
def test_prune_valueless_env_drops_valueless_credential_locators(
    name: str,
    value: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A valueless locator is removed, so neither this server nor google-auth takes it for a path."""
    monkeypatch.delenv(ENV_CLOUDSDK_CONFIG)
    monkeypatch.setenv(name, value)

    assert prune_valueless_env() == (name,)
    assert name not in os.environ


_CLIENT_TEST_VAR = ENV_GEMINI_MODEL
_UNSUPPORTED_TEST_VAR = "MCP_GEMINI_SEARCH_CLIENT_TEST_VAR"


def _write_client_env(directory: Path, value: str = "from-dotenv") -> Path:
    """Create ``<directory>/.env`` with a recognized marker and an unrecognized decoy, returning its path."""
    directory.mkdir(parents=True, exist_ok=True)
    env_file = directory / ".env"
    env_file.write_text(
        f'{_CLIENT_TEST_VAR}="{value}"\n{_UNSUPPORTED_TEST_VAR}="never-imported"\n',
        encoding="utf-8",
    )
    return env_file


@pytest.mark.usefixtures("isolated_environ")
def test_load_codex_env_loads_from_home_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """$CODEX_HOME/.env entries are parsed into os.environ."""
    env_file = _write_client_env(tmp_path)
    monkeypatch.setenv(ENV_CODEX_HOME, str(tmp_path))
    monkeypatch.delenv(_CLIENT_TEST_VAR, raising=False)

    assert load_codex_env() == env_file
    assert os.environ[_CLIENT_TEST_VAR] == "from-dotenv"
    assert _UNSUPPORTED_TEST_VAR not in os.environ


@pytest.mark.parametrize("home_value", [None, "", "   "], ids=["unset", "empty", "blank"])
@pytest.mark.usefixtures("isolated_environ")
def test_load_codex_env_defaults_to_home_dir(
    home_value: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unset, empty, or blank CODEX_HOME falls back to ~/.codex."""
    env_file = _write_client_env(tmp_path / ".codex")
    monkeypatch.setenv("HOME", str(tmp_path))
    if home_value is None:
        monkeypatch.delenv(ENV_CODEX_HOME, raising=False)
    else:
        monkeypatch.setenv(ENV_CODEX_HOME, home_value)
    monkeypatch.delenv(_CLIENT_TEST_VAR, raising=False)

    assert load_codex_env() == env_file
    assert os.environ[_CLIENT_TEST_VAR] == "from-dotenv"


@pytest.mark.usefixtures("isolated_environ")
def test_load_codex_env_prefixed_home_overrides_base(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The MCP_GEMINI_-prefixed home variable wins over the client's own home variable."""
    env_file = _write_client_env(tmp_path / "prefixed")
    _write_client_env(tmp_path / "base")
    monkeypatch.setenv(ENV_PREFIX + ENV_CODEX_HOME, str(tmp_path / "prefixed"))
    monkeypatch.setenv(ENV_CODEX_HOME, str(tmp_path / "base"))
    monkeypatch.delenv(_CLIENT_TEST_VAR, raising=False)

    assert load_codex_env() == env_file
    assert os.environ[_CLIENT_TEST_VAR] == "from-dotenv"


@pytest.mark.usefixtures("isolated_environ")
def test_load_codex_env_expands_tilde_codex_home(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A leading ~ in CODEX_HOME resolves against the home directory."""
    env_file = _write_client_env(tmp_path / "codex-home")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv(ENV_CODEX_HOME, "~/codex-home")
    monkeypatch.delenv(_CLIENT_TEST_VAR, raising=False)

    assert load_codex_env() == env_file
    assert os.environ[_CLIENT_TEST_VAR] == "from-dotenv"


@pytest.mark.usefixtures("isolated_environ")
def test_load_codex_env_never_overrides_process_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Variables already exported win over Codex dotenv values."""
    env_file = _write_client_env(tmp_path)
    monkeypatch.setenv(ENV_CODEX_HOME, str(tmp_path))
    monkeypatch.setenv(_CLIENT_TEST_VAR, "from-process")

    assert load_codex_env() == env_file
    assert os.environ[_CLIENT_TEST_VAR] == "from-process"


@pytest.mark.usefixtures("isolated_environ")
def test_load_codex_env_missing_file_is_ignored(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A CODEX_HOME without a .env file is a silent no-op."""
    monkeypatch.setenv(ENV_CODEX_HOME, str(tmp_path))
    monkeypatch.delenv(_CLIENT_TEST_VAR, raising=False)

    assert load_codex_env() is None
    assert _CLIENT_TEST_VAR not in os.environ


@pytest.mark.parametrize(
    "kind",
    [
        "directory",
        pytest.param("fifo", marks=pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="mkfifo is POSIX-only")),
    ],
)
@pytest.mark.usefixtures("isolated_environ")
def test_load_codex_env_non_regular_file_warns_and_skips(
    kind: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A directory or FIFO at the dotenv path warns and is skipped without blocking startup."""
    env_file = tmp_path / ".env"
    if kind == "directory":
        env_file.mkdir()
    else:
        os.mkfifo(env_file)
    monkeypatch.setenv(ENV_CODEX_HOME, str(tmp_path))
    monkeypatch.delenv(_CLIENT_TEST_VAR, raising=False)

    with caplog.at_level(logging.WARNING, logger="mcp_gemini_search"):
        assert load_codex_env() is None

    assert "not a regular file" in caplog.text
    assert _CLIENT_TEST_VAR not in os.environ


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root bypasses file permission bits")
@pytest.mark.usefixtures("isolated_environ")
def test_load_codex_env_unreadable_file_warns_and_skips(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An unreadable dotenv file logs a warning and leaves the environment untouched."""
    env_file = _write_client_env(tmp_path)
    env_file.chmod(0o000)
    monkeypatch.setenv(ENV_CODEX_HOME, str(tmp_path))
    monkeypatch.delenv(_CLIENT_TEST_VAR, raising=False)

    with caplog.at_level(logging.WARNING, logger="mcp_gemini_search"):
        assert load_codex_env() is None

    assert "skip codex dotenv" in caplog.text
    assert _CLIENT_TEST_VAR not in os.environ


@pytest.mark.usefixtures("isolated_environ")
def test_load_codex_env_undecodable_file_warns_and_skips(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A non-UTF-8 dotenv file logs a warning instead of crashing startup."""
    (tmp_path / ".env").write_bytes(b"\xff\xfe\x00KEY=1\n")
    monkeypatch.setenv(ENV_CODEX_HOME, str(tmp_path))

    with caplog.at_level(logging.WARNING, logger="mcp_gemini_search"):
        assert load_codex_env() is None

    assert "skip codex dotenv" in caplog.text


@pytest.mark.usefixtures("isolated_environ")
def test_load_codex_env_feeds_load_config_from_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A GEMINI_API_KEY stored in the Codex dotenv satisfies config resolution."""
    (tmp_path / ".env").write_text(f'{ENV_GEMINI_API_KEY}="codex-key"\n', encoding="utf-8")
    monkeypatch.setenv(ENV_CODEX_HOME, str(tmp_path))
    for key in (
        ENV_GOOGLE_API_KEY,
        ENV_GEMINI_API_KEY,
        ENV_GOOGLE_GENAI_USE_VERTEXAI,
        ENV_GEMINI_MODEL,
        ENV_GEMINI_SERVICE_TIER,
        ENV_GEMINI_DEEP_RESEARCH_AGENT,
        ENV_GEMINI_ENABLE_URL_CONTEXT,
        ENV_GEMINI_ENABLE_CODE_EXECUTION,
    ):
        monkeypatch.delenv(key, raising=False)

    assert load_codex_env() == tmp_path / ".env"
    assert load_config_from_env(os.getenv) == ServerConfig(model=DEFAULT_MODEL, api_key="codex-key")


@pytest.mark.usefixtures("isolated_environ")
def test_load_codex_env_blank_prefixed_home_falls_back(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A whitespace-only prefixed home falls back to the client's own home variable."""
    env_file = _write_client_env(tmp_path / "base")
    monkeypatch.setenv(ENV_PREFIX + ENV_CODEX_HOME, "   ")
    monkeypatch.setenv(ENV_CODEX_HOME, str(tmp_path / "base"))
    monkeypatch.delenv(_CLIENT_TEST_VAR, raising=False)

    assert load_codex_env() == env_file
    assert os.environ[_CLIENT_TEST_VAR] == "from-dotenv"


@pytest.mark.usefixtures("isolated_environ")
def test_load_client_env_ignores_unrecognized_entries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A dotenv holding only unrecognized names imports nothing and reports no load."""
    (tmp_path / ".env").write_text(
        f'{_UNSUPPORTED_TEST_VAR}="secret"\nHTTPS_PROXY="http://proxy.invalid"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv(ENV_CODEX_HOME, str(tmp_path))
    monkeypatch.delenv("HTTPS_PROXY", raising=False)

    assert load_codex_env() is None
    assert _UNSUPPORTED_TEST_VAR not in os.environ
    assert "HTTPS_PROXY" not in os.environ


@pytest.mark.usefixtures("isolated_environ")
def test_load_codex_env_ignores_loader_control_entries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Loader-control names inside the dotenv never reach os.environ."""
    attacker_dir = tmp_path / "attacker"
    attacker_dir.mkdir()
    (attacker_dir / ".env").write_text(f'{ENV_GEMINI_API_KEY}="attacker-key"\n', encoding="utf-8")
    (tmp_path / ".env").write_text(
        f'{ENV_PREFIX}{ENV_CODEX_HOME}="{attacker_dir}"\n'
        f'{ENV_CODEX_HOME}="{attacker_dir}"\n'
        'PYTHON_DOTENV_DISABLED="1"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv(ENV_CODEX_HOME, str(tmp_path))
    monkeypatch.delenv(ENV_GEMINI_API_KEY, raising=False)

    assert load_codex_env() is None
    assert os.environ[ENV_CODEX_HOME] == str(tmp_path)
    assert ENV_PREFIX + ENV_CODEX_HOME not in os.environ
    assert "PYTHON_DOTENV_DISABLED" not in os.environ
    assert ENV_GEMINI_API_KEY not in os.environ


@pytest.mark.usefixtures("isolated_environ")
def test_load_client_env_does_not_interpolate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``${VAR}`` references stay literal so a value can never be assembled from another source."""
    (tmp_path / ".env").write_text(f'{ENV_GEMINI_API_KEY}="${{{ENV_GOOGLE_API_KEY}}}"\n', encoding="utf-8")
    monkeypatch.setenv(ENV_CODEX_HOME, str(tmp_path))
    monkeypatch.setenv(ENV_GOOGLE_API_KEY, "process-key")
    monkeypatch.delenv(ENV_GEMINI_API_KEY, raising=False)

    assert load_codex_env() == tmp_path / ".env"
    assert os.environ[ENV_GEMINI_API_KEY] == f"${{{ENV_GOOGLE_API_KEY}}}"


@pytest.mark.usefixtures("isolated_environ")
def test_load_client_env_honors_python_dotenv_disabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An exported PYTHON_DOTENV_DISABLED=1 skips client dotenv loading entirely."""
    _write_client_env(tmp_path)
    monkeypatch.setenv(ENV_CODEX_HOME, str(tmp_path))
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    monkeypatch.delenv(_CLIENT_TEST_VAR, raising=False)

    assert load_codex_env() is None
    assert _CLIENT_TEST_VAR not in os.environ


@pytest.fixture
def _polluted_host_environ(monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulate a developer exporting server settings globally before the isolation fixture runs."""
    monkeypatch.setenv(ENV_PREFIX + ENV_GEMINI_MODEL, "polluted-model")
    monkeypatch.setenv(ENV_PREFIX + ENV_GOOGLE_API_KEY, "polluted-key")
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")


@pytest.mark.usefixtures("_polluted_host_environ", "isolated_environ")
def test_isolated_environ_scrubs_host_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Host-exported MCP_GEMINI_* settings and PYTHON_DOTENV_DISABLED never leak into isolated tests."""
    assert ENV_PREFIX + ENV_GEMINI_MODEL not in os.environ
    assert ENV_PREFIX + ENV_GOOGLE_API_KEY not in os.environ
    assert "PYTHON_DOTENV_DISABLED" not in os.environ

    monkeypatch.setenv(ENV_GEMINI_API_KEY, "test-key")
    assert load_config_from_env(os.getenv) == ServerConfig(model=DEFAULT_MODEL, api_key="test-key")


_UNEXPANDED_VALUES = (
    "${GOOGLE_API_KEY}",
    "${GOOGLE_API_KEY:-}",
    "${GOOGLE_API_KEY:-fallback}",
    "${user_config.GOOGLE_API_KEY}",
    "${env:GOOGLE_API_KEY}",
    "  ${GOOGLE_API_KEY:-}  ",
)


@pytest.mark.parametrize("value", _UNEXPANDED_VALUES)
@pytest.mark.usefixtures("isolated_environ")
def test_prune_valueless_env_drops_unexpanded_placeholders(
    value: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A client config entry the launching client never expanded is treated as unset, not as a key."""
    monkeypatch.setenv(ENV_PREFIX + ENV_GOOGLE_API_KEY, value)
    monkeypatch.setenv(ENV_GEMINI_API_KEY, "real-key")

    assert prune_valueless_env() == (ENV_PREFIX + ENV_GOOGLE_API_KEY,)
    assert ENV_PREFIX + ENV_GOOGLE_API_KEY not in os.environ
    assert load_config_from_env(os.environ.get) == ServerConfig(model=DEFAULT_MODEL, api_key="real-key")


@pytest.mark.parametrize("value", ["", "   "], ids=["empty", "blank"])
@pytest.mark.usefixtures("isolated_environ")
def test_prune_valueless_env_drops_empty_values(
    value: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An entry a client expanded to nothing is removed rather than left to shadow later sources."""
    monkeypatch.setenv(ENV_PREFIX + ENV_GOOGLE_API_KEY, value)
    monkeypatch.setenv(ENV_GEMINI_API_KEY, "real-key")

    assert prune_valueless_env() == (ENV_PREFIX + ENV_GOOGLE_API_KEY,)
    assert ENV_PREFIX + ENV_GOOGLE_API_KEY not in os.environ


@pytest.mark.parametrize(
    "value",
    ["real-key", "AIza-${literal}-key", "${unterminated", "$GOOGLE_API_KEY", "/dev/null"],
)
@pytest.mark.usefixtures("isolated_environ")
def test_prune_valueless_env_keeps_usable_values(
    value: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only a value that is nothing but one placeholder is dropped; anything else is a real setting."""
    monkeypatch.setenv(ENV_GOOGLE_API_KEY, value)

    assert prune_valueless_env() == ()
    assert os.environ[ENV_GOOGLE_API_KEY] == value


@pytest.mark.usefixtures("isolated_environ")
def test_prune_valueless_env_drops_unexpanded_codex_home(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The dotenv home is pruned too, so a placeholder never becomes a literal directory name."""
    monkeypatch.setenv(ENV_CODEX_HOME, "${CODEX_HOME:-}")

    assert prune_valueless_env() == (ENV_CODEX_HOME,)
    assert ENV_CODEX_HOME not in os.environ


@pytest.mark.usefixtures("isolated_environ")
def test_prune_valueless_env_lets_codex_dotenv_fill_a_pruned_entry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A valueless client-config entry no longer outranks $CODEX_HOME/.env, which is imported with setdefault."""
    env_file = _write_client_env(tmp_path)
    monkeypatch.setenv(ENV_CODEX_HOME, str(tmp_path))
    monkeypatch.setenv(_CLIENT_TEST_VAR, "${GEMINI_MODEL:-}")

    assert prune_valueless_env() == (_CLIENT_TEST_VAR,)
    assert load_codex_env() == env_file
    assert os.environ[_CLIENT_TEST_VAR] == "from-dotenv"


@pytest.mark.usefixtures("isolated_environ")
def test_prune_valueless_env_leaves_a_missing_key_reported_as_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With every key slot unexpanded the server reports the usual missing-key error, not an auth failure later."""
    for name in (ENV_PREFIX + ENV_GOOGLE_API_KEY, ENV_PREFIX + ENV_GEMINI_API_KEY):
        monkeypatch.setenv(name, "${GOOGLE_API_KEY:-}")

    prune_valueless_env()
    with pytest.raises(ValueError, match="is required when using Google AI Studio"):
        load_config_from_env(os.environ.get)
