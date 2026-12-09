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

"""Environment-driven configuration and client construction for the server."""

from __future__ import annotations

from dataclasses import dataclass
import errno
import os
from pathlib import Path
import re
import stat
from typing import TYPE_CHECKING
import warnings

from dotenv import dotenv_values
from google import genai
import google.auth
from google.auth.credentials import CredentialsWithQuotaProject, with_scopes_if_required
import orjson

from mcp_gemini_search._logging import logger
from mcp_gemini_search.research import DEEP_RESEARCH_AGENT as DEFAULT_DEEP_RESEARCH_AGENT


if TYPE_CHECKING:
    from collections.abc import Callable

    from google.auth.credentials import Credentials


ENV_PREFIX = "MCP_GEMINI_"

ENV_GEMINI_MODEL = "GEMINI_MODEL"
ENV_GOOGLE_API_KEY = "GOOGLE_API_KEY"
ENV_GEMINI_API_KEY = "GEMINI_API_KEY"
ENV_GOOGLE_CLOUD_PROJECT = "GOOGLE_CLOUD_PROJECT"
ENV_GOOGLE_CLOUD_LOCATION = "GOOGLE_CLOUD_LOCATION"
ENV_GOOGLE_GENAI_USE_VERTEXAI = "GOOGLE_GENAI_USE_VERTEXAI"
ENV_GEMINI_ENABLE_URL_CONTEXT = "GEMINI_ENABLE_URL_CONTEXT"
ENV_GEMINI_ENABLE_CODE_EXECUTION = "GEMINI_ENABLE_CODE_EXECUTION"
ENV_GEMINI_DEEP_RESEARCH_AGENT = "GEMINI_DEEP_RESEARCH_AGENT"
ENV_GEMINI_SERVICE_TIER = "GEMINI_SERVICE_TIER"
ENV_CODEX_HOME = "CODEX_HOME"
ENV_GOOGLE_APPLICATION_CREDENTIALS = "GOOGLE_APPLICATION_CREDENTIALS"
ENV_CLOUDSDK_CONFIG = "CLOUDSDK_CONFIG"
ENV_GOOGLE_CLOUD_QUOTA_PROJECT = "GOOGLE_CLOUD_QUOTA_PROJECT"

CONFIG_ENV_VARS = (
    ENV_GEMINI_MODEL,
    ENV_GOOGLE_API_KEY,
    ENV_GEMINI_API_KEY,
    ENV_GOOGLE_CLOUD_PROJECT,
    ENV_GOOGLE_CLOUD_LOCATION,
    ENV_GOOGLE_GENAI_USE_VERTEXAI,
    ENV_GEMINI_ENABLE_URL_CONTEXT,
    ENV_GEMINI_ENABLE_CODE_EXECUTION,
    ENV_GEMINI_DEEP_RESEARCH_AGENT,
    ENV_GEMINI_SERVICE_TIER,
)
"""Unprefixed configuration names; each is also recognized under ``ENV_PREFIX``."""

_CLIENT_IMPORT_VARS = frozenset(CONFIG_ENV_VARS) | {ENV_PREFIX + name for name in CONFIG_ENV_VARS}

_CLIENT_ENV_VARS = _CLIENT_IMPORT_VARS | {
    ENV_CODEX_HOME,
    ENV_PREFIX + ENV_CODEX_HOME,
    ENV_GOOGLE_APPLICATION_CREDENTIALS,
    ENV_CLOUDSDK_CONFIG,
    ENV_GOOGLE_CLOUD_QUOTA_PROJECT,
}
"""Every name this server reads from the environment, importable or not.

The two credential-file locators and the quota project are read by google-auth
as well, which applies any non-empty value as given. Pruning them like the
rest means a blank value or an unexpanded client placeholder is never taken
for a path, and never replaces the quota project a credential file names.
"""

_ENV_PLACEHOLDER = re.compile(r"\$\{[^{}]*\}")
"""A client config entry left unexpanded, e.g. ``${GOOGLE_API_KEY:-}``."""

DEFAULT_MODEL = "gemini-3.1-pro-preview"
DEFAULT_LOCATION = "global"

_SERVICE_TIERS = ("flex", "standard", "priority")

_ADC_FILENAME = "application_default_credentials.json"
_ADC_SCOPES = ("https://www.googleapis.com/auth/cloud-platform",)
_ADC_MAX_BYTES = 1 << 20
"""Far above any real credential file; bounds what a wrong path can make the server read."""

_UTF8_BOM = b"\xef\xbb\xbf"

_PROJECT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9.:_-]{0,254}")
"""The characters a project id uses, including the ``domain.com:project`` form, within a generous length."""

_QUOTA_PROJECT_KEY = "quota_project_id"
_SOURCE_CREDENTIALS_KEY = "source_credentials"

_MISSING_VERTEX_PROJECT = (
    f'"{ENV_GOOGLE_CLOUD_PROJECT}" or "{ENV_PREFIX}{ENV_GOOGLE_CLOUD_PROJECT}" environment '
    "variable is required when using Google Vertex AI"
)


@dataclass(frozen=True, slots=True)
class ServerConfig:
    """Immutable server configuration resolved from the environment."""

    model: str
    vertexai: bool = False
    api_key: str = ""
    project: str = ""
    location: str = ""
    url_context: bool = False
    code_execution: bool = False
    deep_research_agent: str = DEFAULT_DEEP_RESEARCH_AGENT
    service_tier: str = ""
    credentials_file: str = ""

    def new_client(self) -> genai.Client:
        """Create a new genai.Client based on the server configuration.

        A Vertex AI configuration that names a credential file loads it here
        and hands the credentials to the SDK, so a broken file stops the
        server at startup with a message this server wrote, rather than
        failing the first tool call with whatever the SDK raises. Without a
        file the SDK looks for credentials itself on the first request, which
        is how a metadata server is reached.

        The Vertex AI project is the configured one, else the project the
        credential file names, else its quota project. Credentials that carry
        a quota project make the SDK send it as ``x-goog-user-project`` on
        every request, as Google clients do.

        Raises:
            ValueError: If the settings are mutually exclusive, or the
                credential file cannot be loaded or no project can be
                resolved from it.
        """
        credentials = None
        project = self.project
        if self.credentials_file:
            credentials, file_project = _load_adc_file(self.credentials_file)
            quota_project = _project_name(credentials.quota_project_id)
            candidates = (
                (project, "the environment"),
                (file_project, "the credential file"),
                (quota_project, "the quota project of the credentials"),
            )
            project, source = next(((value, origin) for value, origin in candidates if value), ("", ""))
            if not project:
                raise ValueError(f"{_MISSING_VERTEX_PROJECT}: {self.credentials_file} names no project")
            logger.info("vertex ai project %s, from %s; quota project %s", project, source, quota_project or "none")
        return genai.Client(
            vertexai=self.vertexai,
            api_key=self.api_key or None,
            credentials=credentials,
            project=project or None,
            location=self.location or None,
        )


def load_config_from_env(getenv: Callable[[str], str | None], adc_file: Path | None = None) -> ServerConfig:
    """Resolve the server configuration from environment variable lookups.

    ``getenv`` may return ``None`` for missing keys (``os.getenv`` style);
    missing values are treated as empty strings. Every variable is also
    recognized under the ``MCP_GEMINI_`` prefix (e.g. ``MCP_GEMINI_GEMINI_MODEL``),
    and a non-blank prefixed value wins over the unprefixed name so this server
    can be configured independently of tools sharing the generic variables. For
    the API key pair, both prefixed keys win over both unprefixed keys.

    ``adc_file`` is the Application Default Credentials file found on this
    machine (see ``find_adc_file``), or ``None``. The google-genai SDK accepts
    such credentials only on its Vertex AI backend, so the file selects Vertex
    AI when no API key is configured, and lets the project be left out of the
    environment in favor of the one the file names. An API key always wins
    over the file, and a ``GOOGLE_GENAI_USE_VERTEXAI`` set to a falsy value
    keeps the file from selecting a backend that bills a Cloud project.
    Whenever Vertex AI is selected and a file was found, the configuration
    carries its path so the client authenticates with exactly that file.

    Raises:
        ValueError: If no usable credential is configured, a Vertex AI project
            is required but missing, ``GOOGLE_APPLICATION_CREDENTIALS`` names
            no file while Vertex AI is selected, or the service tier is not
            recognized.
    """

    def raw(key: str) -> str:
        return getenv(key) or ""

    def resolve(key: str) -> tuple[str, str]:
        prefixed_key = ENV_PREFIX + key
        prefixed = raw(prefixed_key)
        if prefixed.strip():
            return prefixed_key, prefixed
        return key, raw(key)

    def lookup(key: str) -> str:
        return resolve(key)[1]

    model = lookup(ENV_GEMINI_MODEL).strip() or DEFAULT_MODEL
    url_context = _is_enabled(lookup(ENV_GEMINI_ENABLE_URL_CONTEXT))
    code_execution = _is_enabled(lookup(ENV_GEMINI_ENABLE_CODE_EXECUTION))
    deep_research_agent = lookup(ENV_GEMINI_DEEP_RESEARCH_AGENT).strip() or DEFAULT_DEEP_RESEARCH_AGENT
    service_tier_var, raw_service_tier = resolve(ENV_GEMINI_SERVICE_TIER)
    service_tier = raw_service_tier.strip().lower()
    if service_tier and service_tier not in _SERVICE_TIERS:
        allowed = ", ".join(f'"{tier}"' for tier in _SERVICE_TIERS)
        raise ValueError(f'"{service_tier_var}" must be one of {allowed} (or unset); got {raw_service_tier!r}')

    api_key = _first_non_empty(
        raw(ENV_PREFIX + ENV_GOOGLE_API_KEY),
        raw(ENV_PREFIX + ENV_GEMINI_API_KEY),
        raw(ENV_GOOGLE_API_KEY),
        raw(ENV_GEMINI_API_KEY),
    )
    vertex_switch_var, raw_vertex_switch = resolve(ENV_GOOGLE_GENAI_USE_VERTEXAI)
    vertex_switch = raw_vertex_switch.strip()
    adc_selects_vertex = adc_file is not None and not api_key and not vertex_switch

    if _is_enabled(vertex_switch) or adc_selects_vertex:
        dangling = raw(ENV_GOOGLE_APPLICATION_CREDENTIALS)
        if adc_file is None and dangling.strip():
            raise ValueError(
                f'"{ENV_GOOGLE_APPLICATION_CREDENTIALS}" does not name a file to use for Vertex AI: {dangling!r}'
            )
        project = lookup(ENV_GOOGLE_CLOUD_PROJECT)
        if not project and adc_file is None:
            raise ValueError(_MISSING_VERTEX_PROJECT)
        location = lookup(ENV_GOOGLE_CLOUD_LOCATION) or DEFAULT_LOCATION
        return ServerConfig(
            model=model,
            vertexai=True,
            project=project,
            location=location,
            url_context=url_context,
            code_execution=code_execution,
            deep_research_agent=deep_research_agent,
            service_tier=service_tier,
            credentials_file=str(adc_file) if adc_file is not None else "",
        )

    if not api_key:
        if adc_file is not None:
            why_no_adc = (
                f', and "{vertex_switch_var}" refuses Vertex AI, so the credential file {adc_file} was not used'
            )
        elif vertex_switch:
            why_no_adc = ""
        elif (dangling := raw(ENV_GOOGLE_APPLICATION_CREDENTIALS)).strip():
            why_no_adc = (
                f', and "{ENV_GOOGLE_APPLICATION_CREDENTIALS}" does not name a file to use for Vertex AI: {dangling!r}'
            )
        else:
            why_no_adc = ", and no Application Default Credentials file was found for Vertex AI"
        raise ValueError(
            f'"{ENV_GOOGLE_API_KEY}" or "{ENV_GEMINI_API_KEY}" (or an "{ENV_PREFIX}"-prefixed variant) '
            f"environment variable is required when using Google AI Studio{why_no_adc}"
        )
    return ServerConfig(
        model=model,
        api_key=api_key,
        url_context=url_context,
        code_execution=code_execution,
        deep_research_agent=deep_research_agent,
        service_tier=service_tier,
    )


def find_adc_file() -> Path | None:
    """Locate the Application Default Credentials file on this machine.

    The lookup repeats google-auth's own order, so the file is the one any
    other Google client on the machine would use:
    ``GOOGLE_APPLICATION_CREDENTIALS`` when set, otherwise ``application_default_credentials.json`` in the gcloud
    configuration directory -- ``CLOUDSDK_CONFIG``, the ``gcloud`` directory
    under ``%APPDATA%`` on Windows, ``~/.config/gcloud`` elsewhere. That last
    file is the one ``gcloud auth application-default login`` writes. Only the
    path is checked; the content is parsed when the client is created.

    Credentials that exist without a file, such as a metadata server, are not
    detected here and still need ``GOOGLE_GENAI_USE_VERTEXAI``.

    Returns:
        The path when it names an existing regular file, ``None`` otherwise.
    """
    explicit = os.getenv(ENV_GOOGLE_APPLICATION_CREDENTIALS)
    if explicit:
        path = Path(explicit)
    else:
        config_dir = os.getenv(ENV_CLOUDSDK_CONFIG)
        try:
            if config_dir:
                base = Path(config_dir)
            elif os.name == "nt":
                base = Path(os.getenv("APPDATA") or os.getenv("SYSTEMDRIVE", "C:") + "\\") / "gcloud"
            else:
                base = Path.home() / ".config" / "gcloud"
        except RuntimeError as e:
            logger.warning("skip application default credentials: cannot resolve home directory: %s", e)
            return None
        path = base / _ADC_FILENAME
    return path if path.is_file() else None


def _load_adc_file(path: str) -> tuple[Credentials, str]:
    """Load the credentials in ``path`` and the project that file names, if any.

    Nothing but the file is touched. google-auth is given no scopes while it
    parses, because with scopes it resolves the project of a workload identity
    file over the network; the scope is attached afterwards instead, the way
    ``google.auth.default`` does it. No ``gcloud`` subprocess is started and no
    metadata server is contacted either, so startup does not depend on the
    network or on the server's ``PATH``. A service account key names a
    project; a gcloud login file names none, and its quota project is left for
    the caller to fall back on.

    A quota project that is not a usable name -- a list or a number in the
    file, or a malformed ``GOOGLE_CLOUD_QUOTA_PROJECT`` -- is removed before
    it can travel on, because google-auth and the SDK send it as a header
    value and quote it in the error they raise when it is rejected.

    Every error message is written here from the path alone, and raised
    outside the ``except`` blocks so the original exception is not chained:
    google-auth quotes malformed fields verbatim, private key included.

    Raises:
        ValueError: If the file cannot be read or does not hold credentials.
    """
    problem = ""
    credentials = None
    project: object = None
    try:
        info = orjson.loads(_read_credential_file(path).removeprefix(_UTF8_BOM))
    except OSError as e:
        problem = f"cannot read {path} ({e.strerror or type(e).__name__})"
    except orjson.JSONDecodeError:
        problem = f"{path} is not valid JSON"
    else:
        if isinstance(info, dict):
            _drop_unusable_quota_projects(info)
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    credentials, project = google.auth.load_credentials_from_dict(info)
                    credentials = with_scopes_if_required(_with_usable_quota_project(credentials), _ADC_SCOPES)
            except Exception as e:
                credentials = None
                problem = f"{path} does not hold usable credentials ({type(e).__name__})"
        else:
            problem = f"{path} does not hold a JSON object"
    if credentials is None:
        raise ValueError(f"load Application Default Credentials: {problem}")
    for warning in caught:
        if not issubclass(warning.category, DeprecationWarning):
            logger.warning("google-auth: %s", warning.message)
    return credentials, _project_name(project)


def _read_credential_file(path: str) -> bytes:
    """Read ``path`` whole, provided it is a regular file of a plausible size.

    The path was only checked by name before this call. Opening it without
    blocking and inspecting the open descriptor means a FIFO put there in the
    meantime cannot hang startup, and the size cap keeps a wrong path from
    being read into memory. Symlinks are followed deliberately.

    Raises:
        OSError: If the file cannot be opened or read, is not a regular file,
            or is larger than ``_ADC_MAX_BYTES``.
    """
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0))
    try:
        status = os.fstat(fd)
        if not stat.S_ISREG(status.st_mode):
            raise OSError(errno.EINVAL, "not a regular file")
        if hasattr(os, "O_NONBLOCK"):
            os.set_blocking(fd, True)
        with os.fdopen(fd, "rb") as stream:
            fd = -1
            data = b"" if status.st_size > _ADC_MAX_BYTES else stream.read(_ADC_MAX_BYTES + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if status.st_size > _ADC_MAX_BYTES or len(data) > _ADC_MAX_BYTES:
        raise OSError(errno.EFBIG, f"larger than {_ADC_MAX_BYTES} bytes")
    return data


def _drop_unusable_quota_projects(info: dict[str, object]) -> None:
    """Delete, in place, every quota project in ``info`` that is not a project name.

    An impersonated service account file nests the credentials it
    impersonates with under ``source_credentials``, and google-auth reads a
    quota project from each level, so the whole chain is cleaned before
    google-auth sees it.
    """
    node: object = info
    while isinstance(node, dict):
        if _QUOTA_PROJECT_KEY in node:
            usable = _project_name(node[_QUOTA_PROJECT_KEY])
            if usable:
                node[_QUOTA_PROJECT_KEY] = usable
            else:
                del node[_QUOTA_PROJECT_KEY]
                logger.warning("ignoring a quota project in the credential file that is not a project name")
        node = node.get(_SOURCE_CREDENTIALS_KEY)


def _with_usable_quota_project(credentials: Credentials) -> Credentials:
    """Return ``credentials`` with a quota project that is a project name, or with none.

    The file's own values are cleaned before loading, so what is left to
    catch here is a ``GOOGLE_CLOUD_QUOTA_PROJECT`` that google-auth applied
    although it is not a project name.

    Raises:
        TypeError: If the quota project is unusable and this kind of
            credentials offers no way to replace it.
    """
    quota_project = credentials.quota_project_id
    usable = _project_name(quota_project)
    if quota_project is None or quota_project == usable:
        return credentials
    if not isinstance(credentials, CredentialsWithQuotaProject):
        raise TypeError("quota project cannot be replaced")
    logger.warning("ignoring a quota project from the environment that is not a project name")
    return credentials.with_quota_project(usable or None)


def _project_name(value: object) -> str:
    """Return ``value`` as a project id, or ``""`` when it cannot be one.

    A credential file is free-form JSON, so a project field can hold a list, a
    number or arbitrary text. Anything that is not made of project id
    characters is treated as absent rather than sent on as a project or
    written to the log.
    """
    if not isinstance(value, str):
        return ""
    name = value.strip()
    return name if _PROJECT_NAME.fullmatch(name) else ""


def prune_valueless_env() -> tuple[str, ...]:
    """Drop recognized environment variables that carry no usable value.

    An MCP client config shared by several clients maps host variables into
    the server's environment, as in ``"MCP_GEMINI_GOOGLE_API_KEY":
    "${GOOGLE_API_KEY:-}"``. Clients that expand ``${VAR}`` substitute an
    empty string when the host variable is unset; Codex CLI does not expand at
    all and passes the placeholder through verbatim. Both spellings are
    absence dressed as a value: an empty string shadows the same name in
    ``$CODEX_HOME/.env``, which is imported without overriding the process
    environment, and an unexpanded placeholder would additionally be used as a
    literal API key that outranks every real one. Removing them restores
    "unset" semantics before anything reads the environment, which keeps such
    a config additive on clients that cannot expand it.

    Only the names in ``_CLIENT_ENV_VARS`` are considered, so unrelated empty
    variables are left alone. Returns the removed names in sorted order.
    """
    removed = []
    for name in sorted(_CLIENT_ENV_VARS):
        value = os.environ.get(name)
        if value is None:
            continue
        stripped = value.strip()
        if stripped and not _ENV_PLACEHOLDER.fullmatch(stripped):
            continue
        del os.environ[name]
        removed.append(name)
    return tuple(removed)


def load_codex_env() -> Path | None:
    """Import recognized Codex CLI dotenv entries into the process environment.

    Codex CLI keeps user secrets in ``$CODEX_HOME/.env`` (``~/.codex/.env``
    when ``CODEX_HOME`` is unset or blank) without exporting them to the MCP
    servers it spawns, so the file is parsed before the configuration is
    resolved. Only the names in ``CONFIG_ENV_VARS`` and their ``ENV_PREFIX``
    variants are imported; every other entry — including the home variables
    themselves and ``PYTHON_DOTENV_DISABLED`` — never reaches ``os.environ``.
    Variables already present in the process environment always win, and a
    missing, non-regular, or unreadable file is skipped so non-Codex launches
    are unaffected.

    Returns the dotenv path when it contained recognized entries, ``None``
    otherwise.
    """
    env_file = _client_env_file("codex", ENV_CODEX_HOME, ".codex")
    if env_file is None:
        return None
    return _import_client_env("codex", env_file)


def _client_env_file(label: str, env_var: str, default_dirname: str) -> Path | None:
    """Resolve ``$<env_var>/.env`` (``~/<default_dirname>/.env`` fallback).

    ``MCP_GEMINI_<env_var>`` overrides ``<env_var>`` so the server's dotenv
    directory can be relocated without moving the client's own home; blank
    values fall through like every other prefixed variable. Neither name is
    importable from the dotenv file itself, so both must come from the
    process environment.
    """
    home = ""
    for candidate in (os.getenv(ENV_PREFIX + env_var), os.getenv(env_var)):
        if candidate and candidate.strip():
            home = candidate
            break
    try:
        base = Path(home).expanduser() if home else Path.home() / default_dirname
    except RuntimeError as e:
        logger.warning("skip %s dotenv: cannot resolve home directory: %s", label, e)
        return None
    return base / ".env"


def _import_client_env(label: str, env_file: Path) -> Path | None:
    """Import recognized ``env_file`` entries without overriding ``os.environ``.

    The file is opened once and required by ``fstat`` to be a regular file so
    a FIFO swapped in after a path check can never block startup; symlinks are
    followed deliberately. ``${VAR}`` interpolation is disabled so a value
    from one source can never be assembled from another. Honors python-dotenv's
    ``PYTHON_DOTENV_DISABLED`` opt-out.
    """
    if _dotenv_disabled():
        logger.debug("skip %s dotenv %s: disabled by PYTHON_DOTENV_DISABLED", label, env_file)
        return None
    try:
        fd = os.open(env_file, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0))
    except FileNotFoundError, NotADirectoryError:
        return None
    except OSError as e:
        logger.warning("skip %s dotenv %s: %s", label, env_file, e)  # %s, not %r: reprs can embed file bytes
        return None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            logger.warning("skip %s dotenv %s: not a regular file", label, env_file)
            return None
        with os.fdopen(fd, encoding="utf-8") as stream:
            fd = -1
            parsed = dotenv_values(stream=stream, interpolate=False)
    except (OSError, ValueError) as e:
        logger.warning("skip %s dotenv %s: %s", label, env_file, e)
        return None
    finally:
        if fd >= 0:
            os.close(fd)
    recognized = {key: value for key, value in parsed.items() if key in _CLIENT_IMPORT_VARS and value is not None}
    for key, value in recognized.items():
        os.environ.setdefault(key, value)
    return env_file if recognized else None


def _dotenv_disabled() -> bool:
    """Mirror python-dotenv's ``PYTHON_DOTENV_DISABLED`` opt-out for stream parsing."""
    return os.getenv("PYTHON_DOTENV_DISABLED", "").casefold() in {"1", "true", "t", "yes", "y"}


def _first_non_empty(*values: str) -> str:
    """Return the first value that is non-empty after stripping whitespace."""
    for value in values:
        stripped = value.strip()
        if stripped:
            return stripped
    return ""


def _is_enabled(value: str) -> bool:
    """Report whether the value is a recognized truthy flag string."""
    return value.strip().lower() in {"1", "true", "yes", "on"}
