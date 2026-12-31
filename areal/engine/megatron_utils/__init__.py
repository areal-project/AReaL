# SPDX-License-Identifier: Apache-2.0

import sys

from . import staged_muon

# Preserve the original import path for callers and serialized optimizer objects.
gpu_staged_muon = staged_muon
sys.modules[f"{__name__}.gpu_staged_muon"] = staged_muon
