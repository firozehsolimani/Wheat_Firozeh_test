"""Notebook preferences and formatting for Codex app-server metadata."""

import json
import os
import tempfile
from datetime import datetime
from html import escape
from pathlib import Path


SANDBOXES = (
    ("Workspace write", "workspace-write"),
    ("Read only", "read-only"),
    ("Full access (disables Codex sandbox)", "danger-full-access"),
)
SANDBOX_TYPES = {
    "workspaceWrite": "workspace-write", "readOnly": "read-only",
    "dangerFullAccess": "danger-full-access", "externalSandbox": "external sandbox",
}
POLICIES = (
    ("Ask on request", "on-request"),
    ("Ask for untrusted commands", "untrusted"),
    ("Never ask for approval", "never"),
)


def preferences_path():
    base = os.environ.get("XDG_CONFIG_HOME")
    root = Path(base) if base and Path(base).is_absolute() else Path.home() / ".config"
    return root / "jupyter-codex-chat" / "preferences.json"


def load_preferences():
    try:
        values = json.loads(preferences_path().read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(values, dict):
        raise ValueError("Invalid preferences")
    return values


def save_preferences(model, effort, sandbox, approval):
    path = preferences_path()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    values = {
        "model": model, "effort": effort, "approval": approval,
        "sandbox": "workspace-write" if sandbox == "danger-full-access" else sandbox,
    }
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(values, stream)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def active_summary(settings, routed_model=None):
    sandbox = settings["sandbox"]
    model = routed_model or settings["model"]
    if routed_model and routed_model != settings["model"]:
        model = f"{routed_model} (routed from {settings['model']})"
    effort = settings.get("reasoningEffort") or "unreported"
    mode = SANDBOX_TYPES.get(sandbox.get("type"), "unreported")
    approval = settings["approvalPolicy"]
    summary = f"Model {model} · Reasoning {effort} · Sandbox {mode} · Approval {approval}"
    if settings.get("approvalsReviewer") not in (None, "user"):
        summary += f" · Reviewer {settings['approvalsReviewer']}"
    if "networkAccess" in sandbox:
        network = {True: "enabled", False: "restricted"}.get(
            sandbox["networkAccess"], sandbox["networkAccess"],
        )
        summary += f" · Network {network}"
    if sandbox.get("writableRoots"):
        summary += " · Extra writable roots " + ", ".join(sandbox["writableRoots"])
    return summary


def context_summary(usage):
    last = usage["last"]["totalTokens"]
    total = usage["total"]["totalTokens"]
    window = usage.get("modelContextWindow")
    if not isinstance(window, int) or window <= 0:
        return f"Context usage {last:,} tokens · Context limit unavailable · Chat total {total:,}"
    remaining = max(0, window - last)
    return f"Context {last:,} / {window:,} tokens · {remaining:,} remaining · Chat total {total:,}"


def rate_summary(limits):
    lines = []
    for key, limit in limits.items():
        name = limit.get("limitName") or limit.get("limitId") or key
        for window in (limit.get("primary"), limit.get("secondary")):
            if not window:
                continue
            minutes = window.get("windowDurationMins")
            percent = window["usedPercent"]
            line = f"{name} · {minutes:,} min · {percent}% used" if minutes else f"{name} · {percent}% used"
            if window.get("resetsAt") is not None:
                reset = datetime.fromtimestamp(window["resetsAt"]).astimezone()
                line += f" · Resets {reset:%b %d %H:%M %Z}"
            lines.append(escape(line))
    return "<br>".join(lines) or "Rate-limit windows unavailable for this account."
