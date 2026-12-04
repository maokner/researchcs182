"""Does one attention layer help a Gated DeltaNet learn rules in context?"""

import os

# Keep Triton's current floating-point fusion default explicitly (silences a deprecation warning).
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
