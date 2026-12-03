"""Codex chat widgets for JupyterLab."""

import asyncio
import json
import subprocess
from datetime import datetime
from html import escape
from pathlib import Path

import ipywidgets as widgets
from IPython.display import HTML, display
from markdown_it import MarkdownIt

from .codex_rpc import CodexError, CodexRPC
from .codex_settings import (
    POLICIES, SANDBOXES, SANDBOX_TYPES, active_summary, context_summary, load_preferences,
    rate_summary, save_preferences,
)


MARKDOWN = MarkdownIt("commonmark", {"html": False}).enable("table").disable("image")
DIRECTION_BLOCKS = {
    "paragraph_open", "heading_open", "list_item_open", "blockquote_open", "th_open", "td_open",
}
APPROVALS = {
    "item/commandExecution/requestApproval": "Command approval",
    "item/fileChange/requestApproval": "File change approval",
    "item/permissions/requestApproval": "Additional permissions",
}
TOOL_LABELS = {
    "commandExecution": "Command", "fileChange": "File changes", "mcpToolCall": "MCP tool",
    "dynamicToolCall": "Tool", "collabAgentToolCall": "Agent tool", "subAgentActivity": "Agent",
    "webSearch": "Web search", "contextCompaction": "Context compaction",
}
TURN_STATUS = {"completed": "Ready", "interrupted": "Stopped", "failed": "Turn failed"}
ERROR_HELP = {
    "unauthorized": "Check `codex login status` in a RenkuLab terminal.",
    "sandboxError": "Codex reported a sandbox error. Review the project’s Codex configuration.",
    "usageLimitExceeded": "The Codex usage limit was reached.",
    "rateLimitExceeded": "Codex is rate limited. Try again later.",
    "contextWindowExceeded": "The conversation is too long. Try Compact context or start a New chat.",
}
CSS = """
<style>
.codex-chat { max-width: 950px; gap: 8px; color: var(--jp-ui-font-color1); }
.codex-chat .codex-feed {
    height: min(52vh, 560px); min-height: 220px; overflow: auto;
    flex-direction: column-reverse; border: 1px solid var(--jp-border-color2);
    border-radius: 8px; background: var(--jp-layout-color1);
}
.codex-chat .codex-messages { flex: 0 0 auto; min-width: 0; padding: 8px; }
.codex-chat .codex-label {
    display: block; font-size: 11px; font-weight: 700; margin-bottom: 6px;
    color: var(--jp-ui-font-color2);
}
.codex-chat .codex-message {
    padding: 10px 12px; margin: 4px 0; border-radius: 6px;
    background: var(--jp-layout-color2); line-height: 1.6; overflow-wrap: anywhere;
}
.codex-chat .codex-prose {
    font-family: Tahoma, "Noto Sans Arabic", "DejaVu Sans", sans-serif;
    text-align: start;
}
.codex-chat .codex-prose > :first-child { margin-top: 0; }
.codex-chat .codex-prose > :last-child { margin-bottom: 0; }
.codex-chat .codex-prose p { white-space: pre-wrap; unicode-bidi: plaintext; }
.codex-chat pre, .codex-chat code {
    direction: ltr; unicode-bidi: isolate; text-align: left;
    font-family: var(--jp-code-font-family, monospace);
}
.codex-chat pre {
    padding: 8px; overflow: auto; border-radius: 4px; white-space: pre;
    background: var(--jp-layout-color0);
}
.codex-chat .codex-composer textarea {
    unicode-bidi: plaintext; text-align: start; line-height: 1.7; font-size: 14px;
    font-family: Tahoma, "Noto Sans Arabic", "DejaVu Sans", sans-serif;
}
.codex-chat .codex-approval { border: 1px solid var(--jp-warn-color1); padding: 6px; }
.codex-chat .codex-approval pre { max-height: 260px; }
.codex-chat .codex-settings { padding: 8px 10px; gap: 4px; }
.codex-chat .codex-warning { color: var(--jp-warn-color1); }
.codex-chat .codex-activity { color: var(--jp-ui-font-color2); max-height: 110px; overflow: auto; }
.codex-chat .codex-activity code { white-space: pre-wrap; overflow-wrap: anywhere; }
</style>
"""


def render_message(role, text):
    tokens = MARKDOWN.parse(text)
    for token in tokens:
        if token.type in DIRECTION_BLOCKS:
            token.attrSet("dir", "auto")
    body = MARKDOWN.renderer.render(tokens, MARKDOWN.options, {})
    return (
        f'<article class="codex-message"><span class="codex-label">{escape(role)}</span>'
        f'<div class="codex-prose">{body}</div></article>'
    )


def project_root(directory):
    directory = Path(directory).resolve(strict=True)
    try:
        result = subprocess.run(
            ["git", "-C", str(directory), "rev-parse", "--show-toplevel"],
            capture_output=True, text=True, timeout=3,
        )
    except (OSError, subprocess.TimeoutExpired):
        return directory
    return Path(result.stdout.rstrip("\n")) if result.returncode == 0 else directory


class CodexChat:
    def __init__(self, cwd):
        self.cwd = project_root(cwd)
        self.loop = None
        self.rpc = None
        self.thread_id = None
        self.active_settings = None
        self.routed_model = None
        self.models = {}
        self.requirements = {}
        self.limits = {}
        self.initialized = False
        self.catalog_ready = False
        self.turn_id = None
        self.done = None
        self.running = None
        self.stop_requested = False
        self.items = {}
        self.activity_lines = {}
        self.replies = {}
        self.approvals = {}
        self.sandbox_blocked = False
        self.preferences_error = ""
        try:
            self.preferences = load_preferences()
        except (OSError, ValueError):
            self.preferences = {}
            self.preferences_error = "Could not read saved notebook preferences."

        self.messages = widgets.VBox().add_class("codex-messages")
        feed = widgets.Box([self.messages]).add_class("codex-feed")
        self.directory = widgets.Text(
            value=str(self.cwd), description="Working directory", continuous_update=False,
            style={"description_width": "initial"}, layout=widgets.Layout(flex="1 1 420px"),
        )
        self.change = widgets.Button(
            description="Change folder", tooltip="Use this folder for new chats",
        )
        style = {"description_width": "initial"}
        picker = widgets.Layout(width="auto", flex="1 1 270px", min_width="200px")
        self.model = widgets.Dropdown(description="Model", options=[("Codex default", None)],
                                      style=style, layout=picker)
        self.effort = widgets.Dropdown(description="Reasoning", options=[("Model default", None)],
                                       style=style, layout=picker)
        sandbox = self.preferences.get("sandbox")
        self.sandbox = widgets.Dropdown(
            description="Sandbox", options=SANDBOXES,
            value=sandbox if sandbox in ("read-only", "workspace-write") else "workspace-write",
            style=style, layout=picker,
        )
        approval = self.preferences.get("approval")
        self.approval = widgets.Dropdown(
            description="Approval policy", options=POLICIES,
            value=approval if approval in ("never", "untrusted") else "on-request",
            style=style, layout=picker,
        )
        self.full_access = widgets.Checkbox(description="I understand. Enable full access.",
                                            indent=False, layout=widgets.Layout(width="100%"))
        self.full_warning = widgets.HTML(
            '<span class="codex-warning">Full access disables the Codex sandbox. Commands can access '
            "files and services available to this kernel. RenkuLab and managed restrictions still apply.</span>",
        )
        self.history = widgets.Checkbox(description="Save this chat in local Codex history",
                                        indent=False, layout=widgets.Layout(width="100%"))
        self.refresh = widgets.Button(description="Refresh models")
        self.refresh_account = widgets.Button(description="Refresh account")
        self.catalog_info = widgets.HTML()
        self.account_info = widgets.HTML(value="Refresh account to load usage and rate limits.")
        self.rate_info = widgets.HTML()
        self.config_notice = widgets.HTML()
        self.apply = widgets.Button(description="Apply settings", button_style="primary",
                                    layout=widgets.Layout(width="auto"))
        self.settings = widgets.Accordion(
            children=[widgets.VBox([
                self._row(self.model, self.effort), self._row(self.sandbox, self.approval),
                widgets.HTML("Settings apply when you start or resume a chat."),
                widgets.HTML("Never ask for approval keeps the selected sandbox permissions in force."),
                self.full_warning, self.full_access,
                self._row(self.directory, self.change), self.history,
                self._row(self.apply, self.refresh, self.refresh_account),
                self.catalog_info, self.config_notice, self.account_info, self.rate_info,
            ]).add_class("codex-settings")],
            titles=("Settings",), selected_index=None,
        )
        self.new = widgets.Button(description="New chat")
        self.find = widgets.Button(description="Resume chat…")
        self.compact = widgets.Button(description="Compact context")
        self.saved = widgets.Dropdown(description="Saved chat", options=[], style=style,
                                      layout=widgets.Layout(flex="1 1 370px", width="auto"))
        self.resume = widgets.Button(description="Resume")
        self.saved_row = self._row(self.saved, self.resume)
        self.saved_row.layout.display = "none"
        self.active = widgets.HTML()
        self.context = widgets.HTML()
        self.activity = widgets.HTML().add_class("codex-activity")
        self.prompt = widgets.Textarea(
            placeholder="Message Codex…", rows=3, layout=widgets.Layout(width="100%"),
        ).add_class("codex-composer")
        self.send = widgets.Button(description="Send", button_style="primary")
        self.stop = widgets.Button(description="Stop", disabled=True)
        self.status = widgets.HTML()
        self.review = widgets.VBox()
        self.view = widgets.VBox([
            self._row(self.new, self.find, self.compact), self.saved_row, self.settings,
            self.active, self.context, feed, self.activity, self.review, self.prompt,
            self._row(self.send, self.stop, self.status),
        ]).add_class("codex-chat")
        self.model.observe(self._model_changed, names="value")
        self.sandbox.observe(self._sandbox_changed, names="value")
        self.change.on_click(self._change_folder)
        self.refresh.on_click(lambda _: self._start(self._refresh_models))
        self.refresh_account.on_click(lambda _: self._start(self._refresh_account))
        self.apply.on_click(lambda _: self._start(self._new_chat))
        self.new.on_click(lambda _: self._start(self._new_chat))
        self.find.on_click(lambda _: self._start(self._find_chats))
        self.resume.on_click(self._resume_chat)
        self.compact.on_click(lambda _: self._start(self._run, cancellable=True))
        self.send.on_click(self._send)
        self.stop.on_click(lambda _: self._on_loop(self._stop))
        self._sandbox_changed()
        self._show_active()
        self._show_context()
        self._controls()
        self._status("Ready")

    @staticmethod
    def _row(*children):
        return widgets.HBox(children, layout=widgets.Layout(flex_flow="row wrap", align_items="center"))

    def show(self):
        if self.loop is None:
            self.loop = asyncio.get_running_loop()
        display(HTML(CSS), self.view)
        if not self.initialized:
            self.initialized = True
            self._start(self._refresh_models)

    def _status(self, text):
        self.status.value = f'<span role="status">{escape(text)}</span>'

    def _message(self, role, text):
        box = widgets.HTML(value=render_message(role, text))
        self.messages.children += (box,)
        return box

    def _controls(self, *, cancellable=False):
        busy = self.running is not None
        for widget in (
            self.new, self.find, self.apply, self.change, self.directory, self.refresh,
            self.refresh_account, self.model, self.sandbox, self.approval, self.full_access,
            self.history, self.saved, self.send,
        ):
            widget.disabled = busy
        self.effort.disabled = busy or len(self.effort.options) == 1
        self.compact.disabled = busy or self.thread_id is None
        self.resume.disabled = busy or not self.saved.options
        self.stop.disabled = not cancellable

    def _sandbox_changed(self, _=None):
        full = self.sandbox.value == "danger-full-access"
        if not full:
            self.full_access.value = False
        self.full_access.layout.display = self.full_warning.layout.display = None if full else "none"

    def _model_changed(self, _=None):
        selected = self.effort.value
        model = self.models.get(self.model.value, {})
        default = model.get("defaultReasoningEffort")
        label = f"Model default ({default})" if default else "Model default"
        efforts = [entry["reasoningEffort"] for entry in model.get("supportedReasoningEfforts", [])]
        self.effort.options = [(label, None), *((effort.title(), effort) for effort in efforts)]
        self.effort.value = selected if selected in efforts else None
        self.effort.disabled = self.running is not None or not efforts

    def _show_active(self):
        self.apply.description = "Apply & start new chat" if self.thread_id else "Apply settings"
        if self.active_settings is None:
            self.active.value = "<strong>Active settings</strong> · No active chat"
            return
        summary = active_summary(self.active_settings, self.routed_model)
        storage = "Private chat" if self.active_settings["thread"]["ephemeral"] else "Saved chat"
        self.active.value = f"<strong>{storage}</strong> · {escape(summary)}"

    def _show_context(self, usage=None):
        summary = context_summary(usage) if usage else "Context usage will appear after a model response."
        self.context.value = escape(summary)

    def _start(self, operation, *args, cancellable=False):
        self._on_loop(self._start_task, operation, args, cancellable)

    def _on_loop(self, callback, *args):
        # Widget callbacks can run on a separate ipykernel thread. Keep the
        # subprocess, its futures, and all protocol callbacks on one loop.
        try:
            current = asyncio.get_running_loop()
        except RuntimeError:
            current = None
        if self.loop is None:
            self.loop = current
        if current is self.loop:
            callback(*args)
        else:
            self.loop.call_soon_threadsafe(callback, *args)

    def _start_task(self, operation, args, cancellable):
        if self.running is None:
            self.stop_requested = False
            self.running = asyncio.create_task(self._perform(operation, args))
            self._controls(cancellable=cancellable)

    async def _perform(self, operation, args):
        try:
            await operation(*args)
        except asyncio.CancelledError:
            await self._close_connection()
            if not self.stop_requested:
                raise
            self._status("Stopped")
        except CodexError as error:
            self._status(str(error))
        except OSError:
            self._status("Could not connect to Codex or open the working directory.")
        finally:
            self.turn_id = self.done = self.running = None
            self.items.clear()
            self.replies.clear()
            self.approvals.clear()
            self._show_approvals()
            self._controls()

    async def _connect(self):
        if self.rpc is not None and self.rpc.connected:
            return self.rpc
        await self._close_connection()
        self.rpc = CodexRPC(self.cwd, self._receive, self._disconnected)
        try:
            await self.rpc.connect()
        except CodexError:
            await self._close_connection()
            raise
        return self.rpc

    async def _close_connection(self):
        rpc, self.rpc = self.rpc, None
        self.thread_id = self.active_settings = self.routed_model = None
        self._show_active()
        self._show_context()
        if rpc is not None:
            await rpc.close()

    async def _refresh_models(self):
        self._status("Loading Codex models…")
        rpc = await self._connect()
        catalog, requirements = await asyncio.gather(
            self._model_catalog(rpc),
            rpc.request("configRequirements/read", {}, timeout=10),
            return_exceptions=True,
        )
        notices = [self.preferences_error]
        if isinstance(requirements, CodexError):
            notices.append("Managed settings discovery is unavailable. Codex still validates each request.")
        else:
            if isinstance(requirements, BaseException):
                raise requirements
            self.requirements = requirements.get("requirements") or {}
        for field, choices in (("allowedSandboxModes", SANDBOXES), ("allowedApprovalPolicies", POLICIES)):
            allowed = self.requirements.get(field)
            if allowed is not None:
                labels = [label for label, value in choices if value in allowed]
                notices.append("Managed choices: " + (", ".join(labels) or "none supported by this notebook"))
        if isinstance(catalog, CodexError):
            notices.append(f"Model discovery unavailable. {catalog}")
        else:
            if isinstance(catalog, BaseException):
                raise catalog
            selected = self.model.value if self.catalog_ready else self.preferences.get("model")
            effort = self.effort.value if self.catalog_ready else self.preferences.get("effort")
            self.models = catalog
            self.catalog_ready = True
            options = [(model["displayName"], slug) for slug, model in catalog.items()]
            self.model.options = options or [("Codex default", None)]
            default = next((slug for slug, model in catalog.items() if model.get("isDefault")), None)
            self.model.value = selected if selected in catalog else default or next(iter(catalog), None)
            self._model_changed()
            if selected and selected not in catalog:
                notices.append("The saved model is unavailable. Review the model shown before starting a chat.")
            elif effort in (value for _, value in self.effort.options):
                self.effort.value = effort
            if not options:
                notices.append("Codex returned no selectable models. The server default will be used.")
        self.catalog_info.value = "<br>".join(escape(notice) for notice in notices if notice)
        self._status("Ready" if self.thread_id else "Ready to start a chat")

    async def _model_catalog(self, rpc):
        models = {}
        cursor = None
        while True:
            page = await rpc.request("model/list", {"includeHidden": False, "cursor": cursor}, timeout=12)
            models.update((model["model"], model) for model in page["data"] if not model.get("hidden"))
            cursor = page.get("nextCursor")
            if not cursor:
                return models

    async def _refresh_account(self):
        self._status("Loading account usage…")
        rpc = await self._connect()
        account, rate_limits, usage = await asyncio.gather(
            rpc.request("account/read", {"refreshToken": False}, timeout=12),
            rpc.request("account/rateLimits/read", {}, timeout=40),
            rpc.request("account/usage/read", {}, timeout=40),
            return_exceptions=True,
        )
        lines = []
        if isinstance(account, dict):
            info = account.get("account") or {}
            auth = {"chatgpt": "ChatGPT", "apiKey": "API key", "amazonBedrock": "Amazon Bedrock"}
            account_label = auth.get(info.get("type"), "Sign-in unavailable")
            plan = info.get("planType")
            lines.append(f"{account_label} · {plan}" if plan else account_label)
        if isinstance(usage, dict) and usage["summary"].get("lifetimeTokens") is not None:
            lines.append(f"Account token activity {usage['summary']['lifetimeTokens']:,} lifetime tokens")
        else:
            lines.append("Account token usage unavailable from this CLI or sign-in.")
        self.account_info.value = "<br>".join(escape(line) for line in lines)
        if isinstance(rate_limits, dict):
            limit = rate_limits["rateLimits"]
            self.limits = rate_limits.get("rateLimitsByLimitId") or {limit.get("limitId") or "Codex": limit}
            self.rate_info.value = rate_summary(self.limits)
        else:
            self.rate_info.value = "Account rate limits unavailable from this CLI or sign-in."
        self._status("Ready")

    def _change_folder(self, _):
        self._start(self._set_folder)

    async def _set_folder(self):
        entered = self.directory.value.strip()
        if not entered:
            raise CodexError("Enter a working directory.")
        try:
            directory = (self.cwd / Path(entered).expanduser()).resolve(strict=True)
        except (OSError, RuntimeError, ValueError):
            raise CodexError("That working directory could not be opened.") from None
        if not directory.is_dir():
            raise CodexError("Enter a directory path.")
        self.directory.value = str(directory)
        if directory != self.cwd:
            await self._close_connection()
            self.cwd = directory
            self.messages.children = ()
            self.saved_row.layout.display = "none"
            self.activity.value = self.config_notice.value = ""
            self.requirements = {}
            await self._refresh_models()
        self._status("Ready in the selected folder")

    def _thread_options(self):
        if self.directory.value != str(self.cwd):
            raise CodexError("Click Change folder to apply the working directory.")
        sandbox, approval = self.sandbox.value, self.approval.value
        if sandbox == "danger-full-access" and not self.full_access.value:
            raise CodexError("Confirm the full-access warning in Settings.")
        for field, value in (("allowedSandboxModes", sandbox), ("allowedApprovalPolicies", approval)):
            allowed = self.requirements.get(field)
            if allowed is not None and value not in allowed:
                raise CodexError(f"Managed Codex settings prohibit {value}. Choose an allowed setting.")
        options = {"cwd": str(self.cwd), "sandbox": sandbox, "approvalPolicy": approval}
        if self.model.value:
            options["model"] = self.model.value
            effort = self.effort.value or self.models[self.model.value].get("defaultReasoningEffort")
            if effort:
                options["config"] = {"model_reasoning_effort": effort}
        return options

    async def _open_thread(self, resume_id=None):
        options = self._thread_options()
        self._status("Resuming saved chat…" if resume_id else "Starting Codex chat…")
        if self.thread_id:
            # Resuming on a fresh server applies overrides even if the thread was already loaded.
            await self._close_connection()
        rpc = await self._connect()
        try:
            if resume_id:
                result = await rpc.request("thread/resume", {
                    **options, "threadId": resume_id, "excludeTurns": True,
                }, timeout=60)
            else:
                result = await rpc.request(
                    "thread/start", {**options, "ephemeral": not self.history.value}, timeout=60,
                )
        except CodexError as error:
            raise CodexError(f"{error} Check the selected settings and project configuration.") from None

        effort = options.get("config", {}).get("model_reasoning_effort")
        sandbox = SANDBOX_TYPES.get(result["sandbox"].get("type"))
        mismatches = []
        for label, requested, actual in (
            ("model", options.get("model"), result["model"]),
            ("reasoning effort", effort, result.get("reasoningEffort")),
            ("sandbox", options["sandbox"], sandbox),
            ("approval policy", options["approvalPolicy"], result["approvalPolicy"]),
            ("working directory", options["cwd"], result["cwd"]),
            ("chat storage", not self.history.value if not resume_id else False,
             result["thread"].get("ephemeral")),
        ):
            if requested is not None and actual != requested:
                mismatches.append(label)
        if mismatches:
            await self._close_connection()
            raise CodexError("Codex did not confirm the requested " + ", ".join(mismatches) + ".")
        self.thread_id = result["thread"]["id"]
        self.active_settings = result
        self.routed_model = None
        self.messages.children = ()
        self.saved_row.layout.display = "none"
        self.activity.value = ""
        self._show_active()
        self._show_context()
        try:
            save_preferences(self.model.value, self.effort.value, self.sandbox.value, self.approval.value)
        except OSError:
            self.preferences_error = "Could not save notebook preferences."
            self.config_notice.value = escape(self.preferences_error)

    async def _new_chat(self):
        await self._open_thread()
        self._status("New chat ready")

    async def _find_chats(self):
        self._status("Finding saved Codex chats…")
        rpc = await self._connect()
        result = await rpc.request("thread/list", {"cwd": str(self.cwd), "limit": 20, "archived": False})
        options = []
        for thread in result["data"]:
            stamp = datetime.fromtimestamp(thread["updatedAt"]).astimezone().strftime("%b %d %H:%M")
            title = (thread.get("name") or thread.get("preview") or "Saved chat").replace("\n", " ")
            options.append((f"{stamp} · {title[:80]} · {thread['id'][:8]}", thread["id"]))
        self.saved.options = options
        self.saved.value = options[0][1] if options else None
        self.saved_row.layout.display = None if options else "none"
        self._status("Select a saved chat, then click Resume." if options else "No saved chats in this folder.")

    def _resume_chat(self, _):
        if self.saved.value:
            self._start(self._resume_thread, self.saved.value)

    async def _resume_thread(self, thread_id):
        await self._open_thread(thread_id)
        try:
            result = await self.rpc.request("thread/turns/list", {
                "threadId": thread_id, "limit": 20, "sortDirection": "desc", "itemsView": "full",
            })
        except CodexError:
            self._status("Chat resumed. Previous messages could not be displayed.")
            return
        for turn in reversed(result["data"]):
            for item in turn["items"]:
                if item["type"] == "agentMessage":
                    self._message("Codex", item["text"])
                elif item["type"] == "userMessage":
                    text = "\n".join(part["text"] for part in item["content"] if part["type"] == "text")
                    if text:
                        self._message("You", text)
        self._status("Saved chat resumed")

    def _send(self, _):
        text = self.prompt.value
        if text.strip():
            self._start(self._run, text, cancellable=True)

    async def _run(self, text=None):
        if self.directory.value != str(self.cwd):
            raise CodexError("Click Change folder to apply the working directory.")
        if self.thread_id is None:
            await self._open_thread()
        if self.stop_requested:
            self._status("Stopped")
            return
        done = self.done = asyncio.get_running_loop().create_future()
        self.sandbox_blocked = False
        self.activity_lines.clear()
        self.activity.value = ""
        self.routed_model = None
        self._show_active()
        if text is None:
            self._status("Compacting context…")
            request = self.rpc.request("thread/compact/start", {"threadId": self.thread_id})
        else:
            if self.prompt.value == text:
                self.prompt.value = ""
            self._message("You", text)
            self._status("Working…")
            request = self.rpc.request("turn/start", {
                "threadId": self.thread_id, "input": [{"type": "text", "text": text, "text_elements": []}],
            })
        start = asyncio.create_task(request)
        try:
            completed, _ = await asyncio.wait((start, done), return_when=asyncio.FIRST_COMPLETED)
            if start in completed:
                result = start.result()
                if result.get("turn"):
                    self._turn_started(result["turn"]["id"])
            if await done is None:
                raise CodexError("Disconnected from Codex.")
        except CodexError as error:
            if start.cancelled() or not start.done() or error.code is None:
                await self._close_connection()
            raise
        finally:
            if not start.done():
                start.cancel()
            await asyncio.gather(start, return_exceptions=True)

    def _disconnected(self, rpc):
        if rpc is not self.rpc:
            return
        self.thread_id = self.active_settings = self.routed_model = None
        self._show_active()
        if self.done is not None and not self.done.done():
            self.done.set_result(None)
        elif self.running is None:
            self._status("Disconnected. Start or resume a chat to reconnect.")
            self._controls()

    def _stop(self):
        if self.running is None or self.stop_requested:
            return
        self.stop_requested = True
        self.stop.disabled = True
        self._status("Stopping…")
        if self.done is None:
            asyncio.get_running_loop().call_soon(self.running.cancel)
        elif self.turn_id is not None:
            asyncio.create_task(self._interrupt(self.done))

    def _turn_started(self, turn_id):
        if self.turn_id is None and not self.done.done():
            self.turn_id = turn_id
            if self.stop_requested:
                asyncio.create_task(self._interrupt(self.done))

    async def _interrupt(self, done):
        if done is None or self.done is not done or done.done():
            return
        try:
            await self.rpc.request("turn/interrupt", {
                "threadId": self.thread_id, "turnId": self.turn_id,
            }, timeout=8)
            await asyncio.wait_for(asyncio.shield(done), 5)
        except (CodexError, TimeoutError):
            if not done.done():
                done.set_exception(CodexError("Codex did not confirm the stop. The connection was closed."))

    async def _receive(self, rpc, message):
        if rpc is self.rpc:
            await self._event(message)

    async def _event(self, message):
        method = message["method"]
        params = message.get("params") or {}
        if "id" in message:
            await self._server_request(message["id"], method, params)
            return
        if method == "configWarning":
            summary = params.get("summary", "")
            if "bubblewrap" in summary.lower():
                self.config_notice.value = "Codex is using its bundled Linux sandbox (bubblewrap)."
            else:
                self.config_notice.value = "Codex reported a configuration warning. Check the CLI configuration."
            return
        if method == "account/rateLimits/updated":
            limit = params["rateLimits"]
            self.limits[limit.get("limitId") or "Codex"] = limit
            self.rate_info.value = rate_summary(self.limits)
            return
        if params.get("threadId") != self.thread_id or not self.thread_id:
            return
        if method == "thread/tokenUsage/updated":
            self._show_context(params["tokenUsage"])
            return
        if method == "serverRequest/resolved":
            resolved = self.approvals.pop(params["requestId"], None)
            self._show_approvals()
            if resolved is not None and not self.approvals and not self.stop_requested:
                self._status("Working…")
            return
        if self.done is None or self.done.done():
            return
        if self.turn_id is not None and params.get("turnId", self.turn_id) not in (self.turn_id, None):
            return
        if method == "turn/started":
            self._turn_started(params["turn"]["id"])
        elif method == "turn/completed":
            self._turn_completed(params["turn"])
        elif method == "model/rerouted":
            self.routed_model = params["toModel"]
            self._show_active()
        elif method in {"item/started", "item/completed"}:
            self._item(params["item"], completed=method == "item/completed")
        elif method == "item/agentMessage/delta":
            self._reply(params["itemId"], params["delta"])
        elif method == "item/commandExecution/outputDelta":
            self._activity(params["itemId"], "Command producing output")
        elif method == "item/mcpToolCall/progress":
            self._activity(params["itemId"], "MCP tool in progress", params.get("message", ""))
        elif method == "turn/plan/updated":
            steps = [f"{step['status']} — {step['step']}" for step in params.get("plan", [])]
            self._activity("plan", "Plan updated", " | ".join(steps))
        elif method in {"hook/started", "hook/completed"}:
            run = params["run"]
            self._activity(run["id"], f"Hook · {run['eventName']} · {run['status']}")
        elif method == "error":
            error = params.get("error") or {}
            self._check_sandbox_failure(error.get("message") or "")
            if params.get("willRetry"):
                self._activity("retry", "Codex retrying a request")

    def _turn_completed(self, turn):
        if self.turn_id is not None and turn["id"] != self.turn_id:
            return
        self.done.set_result(turn)
        self._status(TURN_STATUS.get(turn["status"], "Turn ended"))
        if turn["status"] == "failed":
            error = turn.get("error") or {}
            self._check_sandbox_failure(error.get("message") or "")
            reason = error.get("codexErrorInfo")
            help_text = ERROR_HELP.get(reason) if isinstance(reason, str) else None
            detail = f" ({next(iter(reason))})" if isinstance(reason, dict) and reason else ""
            self._message("Codex", help_text or f"The turn failed{detail}. Try again.")

    def _activity(self, item_id, label, detail=""):
        self.activity_lines.pop(item_id, None)
        self.activity_lines[item_id] = (label, detail)
        if len(self.activity_lines) > 6:
            self.activity_lines.pop(next(iter(self.activity_lines)))
        self.activity.value = "<br>".join(
            f"{escape(label)} · <code>{escape(detail[:230])}</code>" if detail else escape(label)
            for label, detail in self.activity_lines.values()
        )

    def _item(self, item, *, completed):
        kind, item_id = item["type"], item["id"]
        if kind == "agentMessage" and completed:
            self._reply(item_id, item["text"], final=True)
        if kind == "reasoning" and not completed:
            self._activity(item_id, "Reasoning in progress")
        if kind not in TOOL_LABELS:
            return
        if not completed:
            self.items[item_id] = item
        else:
            self.items.pop(item_id, None)
        state = item.get("status") or ("completed" if completed else "running")
        state = "running" if state == "inProgress" else state
        detail = item.get("command") or item.get("tool") or item.get("agentPath") or ""
        if kind == "fileChange":
            detail = ", ".join(change["path"] for change in item.get("changes", []))
        self._activity(item_id, f"{TOOL_LABELS[kind]} · {state}", detail)
        if kind == "commandExecution" and completed:
            self._check_sandbox_failure(item.get("aggregatedOutput") or "")

    def _check_sandbox_failure(self, output):
        output = output.lower()
        if self.sandbox_blocked or "namespace" not in output:
            return
        if "bwrap" in output or "operation not permitted" in output:
            self.sandbox_blocked = True
            self._message(
                "Sandbox",
                "RenkuLab blocked a Linux namespace required by the Codex sandbox. "
                "The selected sandbox is still in force.",
            )

    def _reply(self, item_id, text, *, final=False):
        if item_id not in self.replies:
            self.replies[item_id] = (self._message("Codex", ""), "", 0)
        box, previous, last_update = self.replies[item_id]
        content = text if final else previous + text
        now = asyncio.get_running_loop().time()
        if final or now - last_update >= 0.08:
            box.value = render_message("Codex", content)
            last_update = now
        self.replies[item_id] = (box, content, last_update)

    async def _server_request(self, request_id, method, params):
        active = (
            self.done is not None and not self.done.done() and not self.stop_requested
            and params.get("threadId") == self.thread_id
            and params.get("turnId") in (None, self.turn_id)
        )
        if method not in APPROVALS:
            await self.rpc.write(id=request_id, error={
                "code": -32601, "message": "Request unsupported by this notebook client.",
            })
            if active:
                self._activity(request_id, "Interactive Codex request unsupported", method)
            return
        permission_request = method == "item/permissions/requestApproval"
        deny = {"permissions": {}, "scope": "turn"} if permission_request else {"decision": "decline"}
        if not active or self.active_settings["approvalPolicy"] == "never":
            await self.rpc.write(id=request_id, result=deny)
            return

        item = self.items.get(params.get("itemId"), {})
        details = [params.get("reason"), params.get("cwd") or item.get("cwd")]
        if permission_request:
            permissions = params.get("permissions") or {}
            details.append(json.dumps(permissions, ensure_ascii=False, indent=2))
            reviewable = bool(permissions)
            choices = [
                ("Approve for turn", {"permissions": permissions, "scope": "turn"}),
                ("Approve for session", {"permissions": permissions, "scope": "session"}),
            ]
        else:
            if method == "item/commandExecution/requestApproval":
                command = params.get("command") or item.get("command")
                network = params.get("networkApprovalContext")
                if network:
                    details.append(f"{network['protocol']} {network['host']}")
                else:
                    details.append(command)
                reviewable = bool(command or network) and params.get("kind", "command") != "stdin"
            else:
                changes = item.get("changes", [])
                details.append(params.get("grantRoot"))
                details.extend(f"{change['path']}\n{change.get('diff', '')}" for change in changes)
                reviewable = bool(changes) and all(change.get("diff") is not None for change in changes)
            offered = params.get("availableDecisions")
            choices = [
                (label, {"decision": decision})
                for label, decision in (("Approve once", "accept"), ("Approve for session", "acceptForSession"))
                if offered is None or decision in offered
            ]
        preview = "\n\n".join(part for part in details if part)
        reviewable = reviewable and len(preview) <= 12000
        if not reviewable:
            preview = "A complete approval preview is unavailable.\n\n" + preview[:12000]
        buttons = []
        for label, response in choices:
            button = widgets.Button(
                description=label, disabled=not reviewable, button_style="warning",
                layout=widgets.Layout(width="auto"),
            )
            button.on_click(lambda _, result=response: self._on_loop(self._decide, request_id, result))
            buttons.append(button)
        decline = widgets.Button(description="Deny")
        decline.on_click(lambda _: self._on_loop(self._decide, request_id, deny))
        content = widgets.HTML(
            f"<strong>{APPROVALS[method]}</strong><pre>{escape(preview)}</pre>",
        )
        self.approvals[request_id] = widgets.VBox(
            [content, self._row(*buttons, decline)],
        ).add_class("codex-approval")
        self._show_approvals()
        self._status("Waiting for approval")

    def _show_approvals(self):
        self.review.children = tuple(self.approvals.values())

    def _decide(self, request_id, result):
        if request_id in self.approvals and not self.stop_requested:
            self.approvals.pop(request_id)
            self._show_approvals()
            if not self.approvals:
                self._status("Working…")
            asyncio.create_task(self._respond(self.rpc, request_id, result))

    async def _respond(self, rpc, request_id, result):
        try:
            await rpc.write(id=request_id, result=result)
        except CodexError as error:
            if rpc is self.rpc and self.done is not None and not self.done.done():
                self.done.set_exception(error)
