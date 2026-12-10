"""Single entry point to the shared team code used by Member C.

C does not re-split or re-normalise anything on its own:
  * data, split and pinned split hashes come from Member A (through D's ``a_bridge``,
    which checks the stored indices against the team hashes);
  * the batched on-device transform (A's training-only RGB mean/std, optional flip/crop)
    and the metric / prediction-file helpers come from Member D.
No file of A or D is modified.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

C_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = C_ROOT.parent
D_ROOT = Path(os.environ.get('CIFAR10_MEMBER_D_ROOT', REPO_ROOT / 'cifar10_member_d')).resolve()

if not (D_ROOT / 'd_cnn' / 'a_bridge.py').exists():
    raise ImportError(f"Member D's package not found at {D_ROOT}. "
                      'Set CIFAR10_MEMBER_D_ROOT to the cifar10_member_d folder.')
if str(D_ROOT) not in sys.path:
    sys.path.insert(0, str(D_ROOT))

from d_cnn.a_bridge import (A_ROOT, CLASS_NAMES, N_CLASSES, N_TEST, TEAM_TRAIN_SHA256,  # noqa: E402,F401
                            TEAM_VAL_SHA256, a_data, split_manifest, stored_split_indices)
from d_cnn.data import AUGMENTATIONS, BatchTransform, load_split_tensors, nhwc_uint8_to_tensor  # noqa: E402,F401
from d_cnn.metrics import (atomic_write_text, classification_metrics,  # noqa: E402,F401
                           classification_report_frame, confusion, sha256_file, write_json,
                           write_predictions)
