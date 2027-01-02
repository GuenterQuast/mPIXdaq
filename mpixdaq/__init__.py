"""
mPIXdaq: Minimalist Python Script to illustrate data acquisition and
data analysis for the miniPIX EDU device by ADVACAM
"""

import os
import sys

# Import version info
from ._version_info import _get_version_string

# and set version
__version__ = _get_version_string()

# avoid wayland complaints of Qt on Linux; a setting by the user is respected
if sys.platform.startswith("linux"):
    os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
