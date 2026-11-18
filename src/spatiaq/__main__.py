"""``python -m spatiaq info`` / ``python -m spatiaq compare OLD NEW`` (same as the ``spatiaq`` command)."""
import sys

from .cli import main

sys.exit(main())
