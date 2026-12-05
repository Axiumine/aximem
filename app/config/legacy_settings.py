# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Settings of earlier versions that are ignored now, and what the start-up does about them.

``Settings`` ignores names it does not know, so an environment or a dotenv file written for an earlier
version still loads. Without a word that is silent, and not harmless: the old store settings leave the server
on an empty Qdrant, and an old ``FORGETFUL_SCOPES`` used to limit the tools.

Three things follow:

- ``warn_about_legacy_settings`` logs one warning that names every ignored setting and what replaces it.
- ``warn_about_old_config_files`` looks, read-only, at the settings files that earlier versions read from places this
  version does not (the user configuration directory of the old product name and ``docker/.env``). Everything in them
  is ignored, whatever its name, so the warning names the settings (never their values) and says where the file this
  version reads lives.
- ``ensure_legacy_scopes_replaced`` refuses to start when ``FORGETFUL_SCOPES`` is set and ``AXIMEM_SCOPES``
  is not. That is the one removed setting whose silence fails open: the instance would allow every tool
  instead of the tools the operator had chosen.
- ``ensure_no_axmem_variables`` refuses to start when any variable of the old product name (``AXMEM_*``) is set,
  whatever it is, and names each one with its ``AXIMEM_*`` replacement. The rename to Aximem has no aliases; an
  ignored ``AXMEM_SCOPES`` would fail open in the same way, and an ignored ``AXMEM_SERVER`` would send a command
  that was meant for a remote server to the local one.

The list holds exact names, matched without regard to case (as ``Settings`` reads them): a prefix would flag
variables that belong to other software (``POSTGRES_PORT``, ``SQLITE_TMPDIR``, ``DEFAULT_USER_AGENT``).
"""
import logging
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

from dotenv import dotenv_values
from platformdirs import user_config_dir

from app.config.settings import USER_CONFIG_FILE, Settings, settings

logger = logging.getLogger(__name__)

_STORE = "Qdrant is the only store: set QDRANT_URL; data held in a SQL database is not read or migrated"
_AUTH = "authentication is AUTH_MODE (jwt, introspection, static or none) and DEFAULT_TENANT"
_ONNX = (
    "the FastEmbed and ONNX Runtime providers are gone: embeddings and reranking run on the NVIDIA GPU "
    "with TensorRT (EMBEDDING_PROVIDER, RERANKING_PROVIDER)"
)
_FEATURE = "the feature it configured was removed, so the setting has no effect"


def _renamed(new: str) -> str:
    return f"the product was renamed: the variable is {new} now"


def _advice(advice: str, *names: str) -> dict[str, str]:
    return dict.fromkeys(names, advice)


# Every setting that an earlier version read and this one does not, with what replaces it
LEGACY_SETTINGS: dict[str, str] = {
    **_advice(
        _STORE,
        "DATABASE", "DB_LOGGING", "PGPORT", "POSTGRES_DB", "POSTGRES_HOST", "POSTGRES_PASSWORD",
        "POSTGRES_USER", "SQLITE_MEMORY", "SQLITE_PATH",
    ),
    **_advice(
        _AUTH,
        "FASTMCP_SERVER_AUTH", "OAUTH_STORAGE_PATH", "DEFAULT_USER_EMAIL", "DEFAULT_USER_ID", "DEFAULT_USER_NAME",
        "FASTMCP_SERVER_AUTH_GITHUB_BASE_URL", "FASTMCP_SERVER_AUTH_GITHUB_CLIENT_ID",
        "FASTMCP_SERVER_AUTH_GITHUB_CLIENT_SECRET", "FASTMCP_SERVER_AUTH_GITHUB_REQUIRED_SCOPES",
        "FASTMCP_SERVER_AUTH_GOOGLE_BASE_URL", "FASTMCP_SERVER_AUTH_GOOGLE_CLIENT_ID",
        "FASTMCP_SERVER_AUTH_GOOGLE_CLIENT_SECRET", "FASTMCP_SERVER_AUTH_GOOGLE_REQUIRED_SCOPES",
    ),
    **_advice(
        _ONNX,
        "EMBEDDING_ONNX_PROVIDERS", "FASTEMBED_CACHE_DIR", "FASTEMBED_LOCAL_FILES_ONLY",
        "RERANKING_ONNX_PROVIDERS", "RERANKING_THREADS",
    ),
    **_advice(
        _FEATURE,
        "ACTIVITY_ENABLED", "ACTIVITY_RETENTION_DAYS", "ACTIVITY_TRACK_READS", "SSE_MAX_QUEUE_SIZE",
        "CODE_ARTIFACT_CODE_MAX_LENGTH", "CODE_ARTIFACT_DESCRIPTION_MAX_LENGTH",
        "CODE_ARTIFACT_TAGS_MAX_COUNT", "CODE_ARTIFACT_TITLE_MAX_LENGTH",
        "CRITERION_DESCRIPTION_MAX_LENGTH",
        "DOCUMENT_CONTENT_MAX_LENGTH", "DOCUMENT_DESCRIPTION_MAX_LENGTH", "DOCUMENT_TAGS_MAX_COUNT",
        "DOCUMENT_TITLE_MAX_LENGTH",
        "ENTITY_AKA_MAX_COUNT", "ENTITY_NAME_MAX_LENGTH", "ENTITY_NOTES_MAX_LENGTH",
        "ENTITY_RELATIONSHIP_TYPE_MAX_LENGTH", "ENTITY_TAGS_MAX_COUNT", "ENTITY_TYPE_MAX_LENGTH",
        "FILES_ENABLED", "FILE_DESCRIPTION_MAX_LENGTH", "FILE_FILENAME_MAX_LENGTH", "FILE_MAX_SIZE_BYTES",
        "FILE_TAGS_MAX_COUNT",
        "MAX_GRAPH_LIMIT",
        "PLANNING_ENABLED", "PLAN_CONTEXT_MAX_LENGTH", "PLAN_GOAL_MAX_LENGTH", "PLAN_TITLE_MAX_LENGTH",
        "PROJECT_DESCRIPTION_MAX_LENGTH", "PROJECT_NOTES_MAX_LENGTH",
        "SKILLS_ENABLED", "SKILL_ALLOWED_TOOLS_MAX_LENGTH", "SKILL_COMPATIBILITY_MAX_LENGTH",
        "SKILL_CONTENT_MAX_LENGTH", "SKILL_DESCRIPTION_MAX_LENGTH", "SKILL_LICENSE_MAX_LENGTH",
        "SKILL_NAME_MAX_LENGTH", "SKILL_TAG_MAX_LENGTH", "SKILL_TAGS_MAX_COUNT",
        "TASK_AGENT_MAX_LENGTH", "TASK_DESCRIPTION_MAX_LENGTH", "TASK_TITLE_MAX_LENGTH",
    ),
    "FORGETFUL_SCOPES": _renamed("AXIMEM_SCOPES"),
    "FORGETFUL_SERVER": _renamed("AXIMEM_SERVER"),
    "FORGETFUL_TOKEN": _renamed("AXIMEM_TOKEN"),
}

# The product's name before the rename: its user configuration directory is where `auth login` wrote the settings file
OLD_PRODUCT = "forgetful"
# What a name in a settings file looks like; anything else on a line is not listed (a log line stays one readable line)
_SETTING_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")
_LISTED_NAMES = 40

SCOPES_NOTE = (
    "FORGETFUL_SCOPES no longer limits the tools: AXIMEM_SCOPES is '*', so the instance allows every tool."
)


# The prefix of the variables of the release candidates (Axmem 0.6.0rc1 and rc2) and the prefix that replaces it
OLD_PREFIX = "AXMEM_"
NEW_PREFIX = "AXIMEM_"


class LegacySettingsError(ValueError):
    """An earlier setting that restricted the server is still present and nothing replaces it."""


def _dotenv_files() -> list[Path]:
    files = Settings.model_config.get("env_file") or []
    return [Path(f) for f in ([files] if isinstance(files, str | os.PathLike) else files)]


def _configured_values(
    environ: Mapping[str, str] | None, dotenv_paths: Sequence[Path] | None,
) -> dict[str, str]:
    """``{NAME: value}`` of everything the environment and the dotenv files set, as ``Settings`` reads them.

    Names are upper-cased (``Settings`` matches them case-insensitively), a later dotenv file wins over an
    earlier one and the environment wins over every file. A bare ``NAME`` line of a dotenv file sets nothing.
    """
    values: dict[str, str] = {}
    for path in _dotenv_files() if dotenv_paths is None else dotenv_paths:
        if path.is_file():
            values.update({
                name.upper(): value
                for name, value in dotenv_values(path, encoding="utf-8").items()
                if value is not None
            })
    values.update({name.upper(): value for name, value in (os.environ if environ is None else environ).items()})
    return values


def legacy_setting_names(
    environ: Mapping[str, str] | None = None,
    dotenv_paths: Sequence[Path] | None = None,
) -> dict[str, str]:
    """``{NAME: advice}`` for every ignored setting present in the environment or in a dotenv file."""
    values = _configured_values(environ, dotenv_paths)
    return {name: LEGACY_SETTINGS[name] for name in sorted(values) if name in LEGACY_SETTINGS}


def ensure_legacy_scopes_replaced(
    environ: Mapping[str, str] | None = None,
    dotenv_paths: Sequence[Path] | None = None,
) -> None:
    """Refuse to start when ``FORGETFUL_SCOPES`` is set and ``AXIMEM_SCOPES`` is not.

    ``FORGETFUL_SCOPES`` was the instance's ceiling on the tools. It is not read any more, and
    ``AXIMEM_SCOPES`` defaults to ``*``, so an upgraded instance that does not set it would quietly allow
    every tool. Setting ``AXIMEM_SCOPES`` (to the old value, or to ``*`` on purpose) says the operator chose.
    A blank ``FORGETFUL_SCOPES`` restricted nothing (the earlier version could not start with it).

    Raises:
        LegacySettingsError: ``FORGETFUL_SCOPES`` has a value and ``AXIMEM_SCOPES`` is not set anywhere
    """
    values = _configured_values(environ, dotenv_paths)
    if values.get("FORGETFUL_SCOPES", "").strip() and "AXIMEM_SCOPES" not in values:
        raise LegacySettingsError(
            "FORGETFUL_SCOPES is set but is not read any more: it used to limit the tools of this instance, and "
            "without AXIMEM_SCOPES the instance would allow every tool. Set AXIMEM_SCOPES to the scopes you want "
            "(for example the value of FORGETFUL_SCOPES), or to '*' to allow every tool on purpose, and remove "
            "FORGETFUL_SCOPES.",
        )


def ensure_no_axmem_variables(
    environ: Mapping[str, str] | None = None,
    dotenv_paths: Sequence[Path] | None = None,
) -> None:
    """Refuse to start when any variable of the old product name (``AXMEM_*``) is set, in the environment or a dotenv file.

    The rename of Axmem to Aximem has no aliases: a variable of the old name is not read. Ignoring it is not harmless,
    because ``AXMEM_SCOPES`` limited the tools and ``AXIMEM_SCOPES`` defaults to ``*`` (every tool), and an
    ``AXMEM_SERVER`` or ``AXMEM_TOKEN`` would leave a command local or without a credential. So a variable of the old
    name stops the start, even a blank one, and the message names each with the name that replaces it (never a value).

    Raises:
        LegacySettingsError: at least one name starts with ``AXMEM_`` (compared without regard to case, as ``Settings`` reads them)
    """
    old = [name for name in sorted(_configured_values(environ, dotenv_paths)) if name.startswith(OLD_PREFIX)]
    if old:
        listing = ", ".join(f"{name} (now {NEW_PREFIX}{name.removeprefix(OLD_PREFIX)})" for name in old)
        raise LegacySettingsError(
            f"Variables of the old product name are set and are not read any more: {listing}. The product was renamed "
            "from Axmem to Aximem and its variables follow, without aliases. Ignoring them would be unsafe (an ignored "
            "AXMEM_SCOPES would allow every tool), so rename them, in the shell profile, the service file, the client "
            "configuration and the settings files, and start again.",
        )


def warn_about_legacy_settings(
    environ: Mapping[str, str] | None = None,
    dotenv_paths: Sequence[Path] | None = None,
) -> None:
    """Log one warning that names each ignored setting of an earlier version and what replaces it."""
    found = legacy_setting_names(environ, dotenv_paths)
    if not found:
        return
    # "NAME (advice)", never "NAME: advice": the log filter masks the word after "token:" or "password:", and the
    # names of the old settings (POSTGRES_PASSWORD, FORGETFUL_TOKEN, ...) would have it drop a word of the advice
    listing = "; ".join(f"{name} ({advice})" for name, advice in found.items())
    scopes = ""
    if "FORGETFUL_SCOPES" in found and settings.AXIMEM_SCOPES.strip() == "*":
        scopes = f" {SCOPES_NOTE}"
    logger.warning(
        f"Settings of an earlier version are ignored ({listing}).{scopes}", extra={"ignored_settings": list(found)},
    )


def old_dotenv_files() -> list[Path]:
    """The settings files that earlier versions read and this version does not.

    The user configuration directory is the one the platform gives the old product name (``~/.config/forgetful`` on
    Linux, ``~/Library/Application Support/forgetful`` on macOS, the local application data directory on Windows),
    exactly as the old release computed it. ``docker/.env`` was read relative to the working directory. The ``.env``
    of the working directory is still read, so it is not listed.
    """
    return [Path(user_config_dir(OLD_PRODUCT)) / ".env", Path("docker") / ".env"]


def _names_in(path: Path) -> list[str] | None:
    """The settings an existing file sets, upper-cased and sorted (never their values); None when it cannot be read.

    The file is only read: nothing is created, moved or written. A name that a settings file cannot hold is left out,
    and so is a bare ``NAME`` line, which sets nothing.
    """
    try:
        values = dotenv_values(path, encoding="utf-8")
    except (OSError, UnicodeError):
        return None
    return sorted({name.upper() for name, value in values.items() if value is not None and _SETTING_NAME.fullmatch(name)})


def _listing(names: list[str]) -> str:
    shown = [f"{name} ({LEGACY_SETTINGS[name]})" if name in LEGACY_SETTINGS else name for name in names[:_LISTED_NAMES]]
    more = f" and {len(names) - _LISTED_NAMES} more" if len(names) > _LISTED_NAMES else ""
    return "; ".join(shown) + more


def warn_about_old_config_files(old_paths: Sequence[Path] | None = None) -> None:
    """Log one warning for each old settings file that exists: it is not read, so what it sets does not apply.

    A file that sets nothing says nothing. The warning names the settings (never a value), says where the file this
    version reads is (``USER_CONFIG_FILE``, and the file of the working directory) and leaves the old file as it was.
    """
    for path in old_dotenv_files() if old_paths is None else old_paths:
        try:
            if not path.is_file():
                continue
        except OSError:  # a directory above it cannot be searched: nothing can be said about the file
            continue
        names = _names_in(path)
        where = (
            f"Aximem reads {USER_CONFIG_FILE} and the settings file of the working directory: "
            "move the settings you still need there, under the names this version uses"
        )
        if names is None:
            logger.warning(
                f"The settings file {path} of an earlier version exists and cannot be read; Aximem does not read it "
                f"either. {where}.",
                extra={"old_settings_file": str(path)},
            )
        elif names:
            logger.warning(
                f"The settings file {path} of an earlier version is not read any more, so its {len(names)} "
                f"setting(s) do not apply ({_listing(names)}). {where}.",
                extra={"old_settings_file": str(path), "ignored_settings": names},
            )
