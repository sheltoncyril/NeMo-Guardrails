# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Text assessment using a configured decider model."""

import logging
from typing import Any, Dict, Optional

from nemoguardrails import RailsConfig
from nemoguardrails.actions.actions import action
from nemoguardrails.actions.rail_outcome import RailOutcome
from nemoguardrails.http import HTTPClient
from nemoguardrails.library.decision_model.decisions import NoulQuestion
from nemoguardrails.library.decision_model.rail_config import DecisionModelConfig
from nemoguardrails.library.decision_model.request import DecisionModelAuthError
from nemoguardrails.library.decision_model.system_one import SystemOneModel

log = logging.getLogger(__name__)

# The message each direction screens, which is also the key it is sent under in the decider's state.
STATE_KEYS = {"input": "user_message", "output": "bot_message"}
FLOW_EXAMPLE = "decision model check input $rule=jailbreak $model=decider"


def _failure_outcome(metadata: Dict[str, Any], fail_open: bool, reason: str) -> RailOutcome:
    metadata = {**metadata, "error": reason, "fail_open": fail_open}
    if fail_open:
        return RailOutcome.allow(metadata=metadata)
    return RailOutcome.block(reason=reason, metadata=metadata)


@action(is_system_action=True)
async def decision_model_check(
    source: str,
    text: str,
    config: RailsConfig,
    rule: Optional[str] = None,
    model_name: Optional[str] = None,
    http_client: Optional[HTTPClient] = None,
    **kwargs,
) -> RailOutcome:
    """Ask the decider the question of one configured rule about ``text`` and block on a high probability.

    Each call makes one request for one rule, so a flow per rule screens the text against each.

    Args:
        source: Either "input" or "output"; the screened direction.
        text: The text to assess.
        config: The rails configuration object.
        rule: The rule to apply, a key of ``rails.config.decision_model.rules`` (``$rule=`` in the flow).
        model_name: The type of the `models` entry that answers the question (``$model=`` in the flow).
        http_client: Optional shared HTTP client.

    Returns:
        RailOutcome.block() if the answer probability reaches the rule's ``block_if.probability_at_least``,
        or if the decider cannot be reached and ``fail_open`` is false; RailOutcome.allow() otherwise.
        Metadata explains the verdict without carrying the text: ``source``, ``rule``, ``model`` (the
        model type), and, once the decider has answered, its ``probability`` and the rule's ``threshold``.

    Raises:
        ValueError: If ``source`` is invalid, the rail is unconfigured, the rule or model is missing or
            unknown, the model entry is invalid, or its API-key environment variable is unset. These are
            configuration errors.
        DecisionModelAuthError: If the service rejects the credentials (HTTP 401 or 403) and
            ``fail_open`` is false. The engine reports this as a system error rather than a
            refusal, because the fix is the credentials, not the text.
    """
    if source not in STATE_KEYS:
        raise ValueError(
            f"Decision model can only be defined in the following flows: {list(STATE_KEYS)}. Got '{source}'."
        )

    decision_model_config: Optional[DecisionModelConfig] = config.rails.config.decision_model
    if decision_model_config is None:
        raise ValueError("rails.config.decision_model.rules must be configured to use the decision model rail.")
    if not rule:
        raise ValueError(f"The decision model flows require $rule=<rule name>, for example `{FLOW_EXAMPLE}`.")
    rule_config = decision_model_config.rules.get(rule)
    if rule_config is None:
        raise ValueError(
            f"Unknown decision model rule '{rule}'; configured rules: {sorted(decision_model_config.rules)}."
        )
    if not model_name:
        raise ValueError(f"The decision model flows require $model=<model type>, for example `{FLOW_EXAMPLE}`.")
    model_config = next((model for model in config.models if model.type == model_name), None)
    if model_config is None:
        raise ValueError(f"No model of type '{model_name}' is configured for the decision model rail.")

    metadata: Dict[str, Any] = {"source": source, "rule": rule, "model": model_name}
    # Nothing to assess (e.g. an empty or tool-call-only assistant turn): skip the request and the
    # API-key read rather than sending an empty state.
    if not (text or "").strip():
        return RailOutcome.allow(metadata=metadata)

    decider = SystemOneModel.from_model_config(model_config)
    question = NoulQuestion(instructions=rule_config.instructions)
    try:
        answer = await decider.decide(rule, question, {STATE_KEYS[source]: text}, http_client=http_client)
    except DecisionModelAuthError as err:
        log.error("%s", err)
        if decision_model_config.fail_open:
            log.warning("fail_open is enabled; allowing text despite the authentication failure.")
            return _failure_outcome(metadata, True, str(err))
        raise
    except ValueError as err:
        log.warning(
            "Decision model rule '%s' failed (%s); %s.",
            rule,
            err,
            "allowing text" if decision_model_config.fail_open else "blocking text",
        )
        return _failure_outcome(metadata, decision_model_config.fail_open, str(err))

    threshold = rule_config.block_if.probability_at_least
    metadata.update(probability=answer.probability, threshold=threshold)
    if answer.probability >= threshold:
        return RailOutcome.block(reason=f"Decision model flagged: {rule}", metadata=metadata)
    return RailOutcome.allow(metadata=metadata)
