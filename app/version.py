# SPDX-FileCopyrightText: 2025 Scott Raisbeck
# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only AND MIT

"""Version retrieval for Aximem."""

from importlib.metadata import PackageNotFoundError, version


def get_version() -> str:
    """Get version from installed package or fallback to _version.py."""
    try:
        # unpacked: get_version() runs when app.config.settings is imported, and a mutant that hands version() None
        # instead of the name would raise there and end the whole test run, not one test
        return version(*("aximem",))
    except PackageNotFoundError:
        try:
            from app._version import __version__
        except ImportError:
            return "0.0.0-dev"
        return __version__
