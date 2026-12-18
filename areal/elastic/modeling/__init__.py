# SPDX-License-Identifier: Apache-2.0

"""Shared performance models for elastic reconfiguration policies."""

import sys

from .cost import actor, cutover, packing, rollout

# Existing callers and serialized policies can still import the original module paths.
sys.modules.update(
    {
        f"{__name__}.actor": actor,
        f"{__name__}.cutover": cutover,
        f"{__name__}.packing": packing,
        f"{__name__}.rollout": rollout,
    }
)
