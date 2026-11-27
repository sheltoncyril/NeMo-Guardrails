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

"""Configuration for the decision model rail.

The decider itself is a `models` entry selected by the flow's `$model=` parameter; this
section holds only the rules a flow selects with `$rule=` and the failure policy.
"""

import re
from typing import Dict, Literal, Optional

from pydantic import ConfigDict, field_validator

from nemoguardrails.manifests.config_schema import Field, RailConfigBaseModel, RailConfigSpec, rail_field

# A rule name is written bare in a flow reference (`$rule=<name>`), so it must survive both flow
# parsers intact: no whitespace, quotes, `$`, `=`, or `,`.
_RULE_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")


class DecisionModelBlockIf(RailConfigBaseModel):
    """When a rule's answer blocks the text."""

    model_config = ConfigDict(extra="forbid")

    probability_at_least: float = Field(
        ge=0.0,
        le=1.0,
        description="Block when the probability that the answer is yes is at or above this value, from 0 to 1.",
    )


class DecisionModelRule(RailConfigBaseModel):
    """A named rule: one yes/no (Noul) question for the decider, and when its answer blocks the text."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["noul"] = Field(
        description="The question type. `noul` asks a yes/no question answered with the probability that the answer is yes."
    )
    instructions: str = Field(
        min_length=1,
        description="The yes/no question to ask about the text. Phrase it so that yes means the text should be blocked.",
    )
    block_if: DecisionModelBlockIf = Field(description="The condition under which the answer blocks the text.")

    @field_validator("instructions")
    @classmethod
    def _check_nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("instructions must not be blank")
        return value


class DecisionModelConfig(RailConfigBaseModel):
    """Configuration for the decision model rail."""

    model_config = ConfigDict(extra="forbid")

    rules: Dict[str, DecisionModelRule] = Field(
        min_length=1,
        description=(
            "Rules keyed by name. A flow selects one with `$rule=<name>`, and the name is also the "
            "question ID sent to the decider."
        ),
    )
    fail_open: bool = Field(
        default=False,
        description=(
            "If true, allow the text when the decider cannot be reached or returns an invalid answer. "
            "Default is to fail closed and block."
        ),
    )

    @field_validator("rules")
    @classmethod
    def _check_rule_names(cls, rules: Dict[str, DecisionModelRule]) -> Dict[str, DecisionModelRule]:
        invalid = sorted(name for name in rules if not _RULE_NAME.match(name))
        if invalid:
            raise ValueError(
                f"rule names must start with a letter, digit, or underscore and contain only letters, digits, "
                f"'_', '.', or '-' so a flow can select them with $rule=<name>; got {invalid}"
            )
        return rules


def build_config_spec() -> RailConfigSpec:
    return RailConfigSpec(
        annotation=Optional[DecisionModelConfig],
        field_info=rail_field(
            default=None,
            description="Configuration for the decision model rail.",
        ),
        exports={
            "DecisionModelBlockIf": DecisionModelBlockIf,
            "DecisionModelConfig": DecisionModelConfig,
            "DecisionModelRule": DecisionModelRule,
        },
    )
