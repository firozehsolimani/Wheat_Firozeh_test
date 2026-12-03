"""Async JSON Lines transport for the locally installed Codex CLI."""

import asyncio
import json


class CodexError(Exception):
    """An error safe to show without displaying raw server logs."""

    def __init__(self, message, *, code=None):
        super().__init__(message)
        self.code = code


class CodexRPC:
    def __init__(self, cwd, on_event, on_disconnect):
        self.cwd = cwd
        self.on_event = on_event
        self.on_disconnect = on_disconnect
        self.process = None
        self.reader = None
        self.pending = {}
        self.next_id = 0

    @property
    def connected(self):
        return (self.process is not None and self.process.returncode is None
                and self.reader is not None and not self.reader.done())

    async def connect(self):
        try:
            self.process = await asyncio.create_subprocess_exec(
                "codex", "app-server", "--listen", "stdio://",
                cwd=self.cwd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                limit=16 * 1024 * 1024,
            )
        except FileNotFoundError:
            if not self.cwd.is_dir():
                raise CodexError("The Codex working directory could not be opened.") from None
            raise CodexError("Codex CLI is unavailable in this kernel's PATH.") from None
        self.reader = asyncio.create_task(self._read())
        await self.request("initialize", {
            "clientInfo": {"name": "jupyter_codex_chat", "version": "0.1.0"},
        })
        await self.write(method="initialized")

    async def write(self, **message):
        if self.process is None or self.process.returncode is not None:
            raise CodexError("The Codex server is disconnected.")
        try:
            self.process.stdin.write((json.dumps(message) + "\n").encode())
            await asyncio.wait_for(self.process.stdin.drain(), 10)
        except (OSError, TimeoutError):
            raise CodexError("The Codex server connection stopped responding.") from None

    async def request(self, method, params, *, timeout=30):
        self.next_id += 1
        request_id = self.next_id
        future = asyncio.get_running_loop().create_future()
        self.pending[request_id] = (method, future)
        try:
            await self.write(id=request_id, method=method, params=params)
            return await asyncio.wait_for(future, timeout)
        except TimeoutError:
            raise CodexError(f"Codex timed out during {method}.") from None
        finally:
            self.pending.pop(request_id, None)
            if not future.done():
                future.cancel()

    async def _read(self):
        try:
            while line := await self.process.stdout.readline():
                message = json.loads(line)
                if "method" in message:
                    await self.on_event(self, message)
                    continue
                pending = self.pending.get(message.get("id"))
                if pending is None:
                    continue
                method, future = pending
                if future.done():
                    continue
                error = message.get("error")
                if error is None:
                    future.set_result(message["result"])
                    continue
                code = error.get("code")
                if code == -32601:
                    detail = "is unsupported by this Codex CLI"
                else:
                    detail = f"was rejected by Codex (code {code})"
                future.set_exception(CodexError(f"{method} {detail}.", code=code))
        except (OSError, ValueError, KeyError, TypeError, CodexError):
            # Fail pending requests without printing protocol payloads or tool output.
            pass
        finally:
            for _, future in self.pending.values():
                if not future.done():
                    future.set_exception(CodexError("The Codex server disconnected."))
            self.on_disconnect(self)

    async def close(self):
        if self.process is None:
            return
        self.process.stdin.close()
        try:
            await asyncio.wait_for(self.process.wait(), 3)
        except TimeoutError:
            if self.process.returncode is None:
                self.process.terminate()
            try:
                await asyncio.wait_for(self.process.wait(), 3)
            except TimeoutError:
                if self.process.returncode is None:
                    self.process.kill()
                await self.process.wait()
        await asyncio.gather(self.reader, return_exceptions=True)
