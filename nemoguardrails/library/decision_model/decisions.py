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

"""Question and answer types for asking a decider model about a state."""

from dataclasses import dataclass


@dataclass(frozen=True)
class NoulQuestion:
    """A yes/no question about the state."""

    instructions: str


@dataclass(frozen=True)
class NoulAnswer:
    """The probability, from 0 to 1, that the answer to a Noul question is yes."""

    probability: float


# Noul is the only question type so far; another type, such as choice, would widen these to unions.
Question = NoulQuestion
Answer = NoulAnswer
