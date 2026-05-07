from __future__ import annotations

import json
import logging
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

from ..logging_utils import get_logger, log_event, timed_operation
from ..settings import package_root
from .server import LanguageControlMcpServer


class InProcessMcpClient:
    def __init__(self, config: Optional[dict] = None):
        self.logger = get_logger("mcp_client")
        self.server = LanguageControlMcpServer(config)
        self._next_id = 1
        log_event(self.logger, logging.INFO, "mcp_client.in_process.started")
        self.initialize()

    def initialize(self) -> Dict[str, Any]:
        with timed_operation(self.logger, "mcp.initialize", mode="in_process"):
            result = self.server.handle({"jsonrpc": "2.0", "id": self._next_id, "method": "initialize", "params": {}})
        self._next_id += 1
        self.server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"})
        return result["result"]

    def list_tools(self) -> Dict[str, Any]:
        response = self.server.handle({"jsonrpc": "2.0", "id": self._next_id, "method": "tools/list"})
        self._next_id += 1
        return response["result"]

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        with timed_operation(self.logger, "tool.call", mode="in_process", tool=name, arguments=arguments):
            response = self.server.handle(
                {
                    "jsonrpc": "2.0",
                    "id": self._next_id,
                    "method": "tools/call",
                    "params": {"name": name, "arguments": arguments},
                }
            )
        self._next_id += 1
        log_event(
            self.logger,
            logging.INFO,
            "tool.call.result",
            mode="in_process",
            tool=name,
            ok=response["result"]["structuredContent"].get("ok"),
            is_error=response["result"].get("isError"),
        )
        return response["result"]

    def close(self) -> None:
        self.server.close()


class SubprocessMcpClient:
    def __init__(self, backend_mode: Optional[str] = None):
        self.logger = get_logger("mcp_client")
        script = package_root() / "scripts" / "sagittarius_remote_mcp_server.py"
        cmd = [sys.executable, str(script)]
        if backend_mode:
            cmd.extend(["--backend", backend_mode])
        log_event(self.logger, logging.INFO, "mcp_client.subprocess.starting", command=cmd)
        self.process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        self._next_id = 1
        self.backend_mode = backend_mode
        self.initialize()

    def _send(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if not self.process.stdin or not self.process.stdout:
            raise RuntimeError("MCP subprocess pipes are unavailable.")
        started = time.perf_counter()
        self.process.stdin.write(json.dumps(payload, ensure_ascii=True) + "\n")
        self.process.stdin.flush()
        raw = self.process.stdout.readline()
        if not raw:
            stderr = self.process.stderr.read() if self.process.stderr else ""
            log_event(
                self.logger,
                logging.ERROR,
                "mcp_client.subprocess.closed",
                payload=payload,
                stderr=stderr,
            )
            raise RuntimeError("MCP subprocess closed unexpectedly: %s" % stderr)
        response = json.loads(raw)
        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        log_event(
            self.logger,
            logging.INFO,
            "mcp_client.response",
            method=payload.get("method"),
            request_id=payload.get("id"),
            duration_ms=duration_ms,
        )
        return response

    def initialize(self) -> Dict[str, Any]:
        with timed_operation(self.logger, "mcp.initialize", mode="subprocess", backend=self.backend_mode):
            response = self._send({"jsonrpc": "2.0", "id": self._next_id, "method": "initialize", "params": {}})
        self._next_id += 1
        if self.process.stdin:
            self.process.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
            self.process.stdin.flush()
        return response["result"]

    def list_tools(self) -> Dict[str, Any]:
        response = self._send({"jsonrpc": "2.0", "id": self._next_id, "method": "tools/list"})
        self._next_id += 1
        return response["result"]

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        with timed_operation(self.logger, "tool.call", mode="subprocess", tool=name, arguments=arguments):
            response = self._send(
                {
                    "jsonrpc": "2.0",
                    "id": self._next_id,
                    "method": "tools/call",
                    "params": {"name": name, "arguments": arguments},
                }
            )
        self._next_id += 1
        log_event(
            self.logger,
            logging.INFO,
            "tool.call.result",
            mode="subprocess",
            tool=name,
            ok=response["result"]["structuredContent"].get("ok"),
            is_error=response["result"].get("isError"),
        )
        return response["result"]

    def close(self) -> None:
        if self.process.poll() is None:
            log_event(self.logger, logging.INFO, "mcp_client.subprocess.terminating")
            self.process.terminate()
            self.process.wait(timeout=5)
        for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
            if stream:
                try:
                    stream.close()
                except Exception:
                    pass

