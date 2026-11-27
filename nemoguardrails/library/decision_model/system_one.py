# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The System One decider: a `models` entry whose service answers typed questions about a text."""

import logging
import math
import os
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Mapping, Optional
from urllib.parse import urlsplit

from nemoguardrails.http import HTTPClient
from nemoguardrails.library.decision_model.decisions import Answer, NoulAnswer, Question
from nemoguardrails.library.decision_model.request import decision_model_request

if TYPE_CHECKING:
    from nemoguardrails.rails.llm.config import Model

log = logging.getLogger(__name__)

SYSTEM_ONE_ENGINE = "system_one"
# The service's fixed route. `base_url` is only ever the origin it is appended to, never a template.
SYSTEM_ONE_PATH = "/v1/systemone"
DEFAULT_TIMEOUT = 10.0
SUPPORTED_PARAMETERS = frozenset({"base_url", "timeout", "verify_ssl"})


@lru_cache(maxsize=64)
def _warn_once(message: str) -> None:
    # The decider is rebuilt from its `models` entry on every check, so a setting worth a
    # warning would otherwise log once per request.
    log.warning("%s", message)


def _endpoint(model_type: str, base_url: Any, *, requires_https: bool) -> str:
    """Return the System One route on ``base_url``.

    Errors never echo the configured value: a URL can carry credentials.
    """
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError(
            f"Model type '{model_type}' must set parameters.base_url to the System One service URL, "
            "for example https://api.typesafe.ai."
        )
    base_url = base_url.strip()
    try:
        parts = urlsplit(base_url)
        _ = parts.port  # raises ValueError for a malformed port
        valid = parts.scheme.lower() in ("http", "https") and bool(parts.hostname)
    except ValueError:
        valid = False
    if not valid:
        raise ValueError(
            f"Model type '{model_type}': parameters.base_url must be an http:// or https:// URL with a host."
        )
    if "?" in base_url or "#" in base_url or parts.username is not None or parts.password is not None:
        raise ValueError(
            f"Model type '{model_type}': parameters.base_url must not carry a query string, fragment, or credentials."
        )
    if requires_https and parts.scheme.lower() != "https":
        raise ValueError(
            f"Model type '{model_type}': parameters.base_url must use HTTPS when api_key_env_var is set, "
            "so the API key is never sent in the clear."
        )

    origin = base_url.rstrip("/")
    # Accept a base URL that already ends in the route, or in the OpenAI-style /v1 that the model
    # engines also accept, so neither doubles the path.
    for suffix in (SYSTEM_ONE_PATH, "/v1"):
        if origin.endswith(suffix):
            origin = origin[: -len(suffix)]
            break
    return origin + SYSTEM_ONE_PATH


def _timeout(model_type: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"Model type '{model_type}': parameters.timeout must be a positive number of seconds.")
    return float(value)


def _assessed_text(state: Mapping[str, str]) -> str:
    """System One assesses a single text: the assistant reply on output, otherwise the user message."""
    for key in ("bot_message", "user_message"):
        if key in state:
            return state[key]
    raise ValueError("The decision model state must carry a 'user_message' or 'bot_message'.")


@dataclass(frozen=True)
class SystemOneModel:
    """A `models` entry served by the System One API (``engine: system_one``)."""

    endpoint: str
    model: str
    api_key: Optional[str] = field(default=None, repr=False)
    timeout: float = DEFAULT_TIMEOUT
    verify_ssl: bool = True

    @classmethod
    def from_model_config(cls, model_config: "Model") -> "SystemOneModel":
        """Build the decider from its `models` entry, reading the API key from the environment.

        Raises:
            ValueError: If the entry does not use the ``system_one`` engine, its parameters are
                invalid, or its API-key environment variable is unset. These are configuration errors.
        """
        model_type = model_config.type
        if model_config.engine != SYSTEM_ONE_ENGINE:
            raise ValueError(
                f"Model type '{model_type}' uses engine '{model_config.engine}'; "
                f"the decision model rail supports engine '{SYSTEM_ONE_ENGINE}'."
            )

        parameters = model_config.parameters or {}
        api_key_env_var = model_config.api_key_env_var
        # LLMRails copies the key named by api_key_env_var into parameters["api_key"] when it
        # initializes models, so that key is expected there; the rail never reads it.
        unknown = sorted(set(parameters) - SUPPORTED_PARAMETERS - {"api_key"})
        if unknown:
            _warn_once(
                f"Decision model: model type '{model_type}' ignores unknown parameters {unknown}; "
                f"supported parameters are {sorted(SUPPORTED_PARAMETERS)}."
            )
        if "api_key" in parameters and not api_key_env_var:
            _warn_once(
                f"Decision model: model type '{model_type}' ignores parameters.api_key; set api_key_env_var "
                "to the name of the environment variable that holds the key."
            )
        verify_ssl = parameters.get("verify_ssl", True)
        if not isinstance(verify_ssl, bool):
            raise ValueError(f"Model type '{model_type}': parameters.verify_ssl must be true or false.")
        if not verify_ssl:
            _warn_once(f"Decision model: TLS verification is disabled for model type '{model_type}'.")

        endpoint = _endpoint(model_type, parameters.get("base_url"), requires_https=bool(api_key_env_var))
        timeout = _timeout(model_type, parameters.get("timeout", DEFAULT_TIMEOUT))

        api_key = None
        if api_key_env_var:
            api_key = os.environ.get(api_key_env_var) or None
            if api_key is None:
                raise ValueError(f"{api_key_env_var} environment variable not set.")

        return cls(
            endpoint=endpoint,
            model=model_config.model,
            api_key=api_key,
            timeout=timeout,
            verify_ssl=verify_ssl,
        )

    async def decide(
        self,
        name: str,
        question: Question,
        state: Mapping[str, str],
        *,
        http_client: Optional[HTTPClient],
    ) -> Answer:
        """Ask one question about ``state``; ``name`` is its question ID in the request.

        Raises:
            DecisionModelAuthError: If the service answers 401 or 403.
            ValueError: If the call fails, times out, or the answer is malformed. Messages never
                include the assessed text.
        """
        assessment = await decision_model_request(
            _assessed_text(state),
            {name: question.instructions},
            self.endpoint,
            self.model,
            self.api_key,
            http_client=http_client,
            timeout=self.timeout,
            verify_ssl=self.verify_ssl,
        )
        return NoulAnswer(probability=assessment.scores[name])
