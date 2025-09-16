"""
Optional environment configuration for model selection.
This file is not imported by the application by default.
"""

import os

# Default small model for quick local testing; override with environment variable HF_MODEL
DEFAULT_HF_MODEL = os.getenv("HF_MODEL", "sshleifer/tiny-gpt2")

api_key = os.getenv("OPENAI_API_KEY")
