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

"""Shared interaction factories and golden-file helpers for the test suite."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from google.genai import interactions
import orjson


GOLDEN_DIR = Path(__file__).parent / "golden"


def load_golden(name: str) -> dict[str, Any]:
    """Load a golden JSON-RPC response from ``tests/golden`` by file name."""
    return orjson.loads((GOLDEN_DIR / name).read_text(encoding="utf-8"))


def golden_tool(name: str) -> dict[str, Any]:
    """Return one tool declaration from the golden ``tools/list`` response."""
    tools: list[dict[str, Any]] = load_golden("tools_list.json")["result"]["tools"]
    return next(tool for tool in tools if tool["name"] == name)


def write_authorized_user_adc(path: Path, quota_project: str = "") -> Path:
    """Write a credential file in the shape ``gcloud auth application-default login`` produces.

    The client id is not gcloud's own, so google-auth loads the file without
    its end-user-credentials warning. ``quota_project`` is left out of the
    file when empty, as it is for a login made with no project configured.
    """
    info = {
        "type": "authorized_user",
        "client_id": "test-client-id.apps.googleusercontent.com",
        "client_secret": "test-client-secret",
        "refresh_token": "test-refresh-token",
    }
    if quota_project:
        info["quota_project_id"] = quota_project
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(orjson.dumps(info))
    return path


def write_service_account_adc(path: Path, project_id: str, private_key: Any = None) -> Path:
    """Write a service account key file for ``project_id`` signed by a throwaway RSA key.

    ``private_key`` replaces the generated PEM, to build a file whose key
    field is malformed.
    """
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    info = {
        "type": "service_account",
        "project_id": project_id,
        "private_key_id": "test-key-id",
        "private_key": pem.decode("ascii") if private_key is None else private_key,
        "client_email": f"test@{project_id}.iam.gserviceaccount.com",
        "client_id": "0",
        "token_uri": "https://oauth2.googleapis.com/token",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(orjson.dumps(info))
    return path


def url_citation(url: str, title: str, end_index: int) -> interactions.URLCitation:
    """Build a ``url_citation`` annotation ending at ``end_index``."""
    return interactions.URLCitation(url=url, title=title, start_index=0, end_index=end_index)


def text_block(text: str, *annotations: interactions.URLCitation) -> interactions.TextContent:
    """Build a text content block, attaching ``annotations`` when given."""
    return interactions.TextContent(text=text, annotations=list(annotations) or None)


def model_output(*blocks: Any) -> interactions.ModelOutputStep:
    """Build a ``model_output`` step from content blocks."""
    return interactions.ModelOutputStep(content=list(blocks))


def interaction(
    *steps: Any,
    status: str = "completed",
    interaction_id: str | None = None,
) -> interactions.Interaction:
    """Build an interaction in ``status`` carrying ``steps``."""
    return interactions.Interaction(id=interaction_id, status=status, steps=list(steps))
