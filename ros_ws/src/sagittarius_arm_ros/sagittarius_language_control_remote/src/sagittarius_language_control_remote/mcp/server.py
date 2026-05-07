from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from typing import Any, Dict, Optional, Sequence

from ..cli_utils import strip_ros_special_args
from ..factory import build_backend
from ..llm_config import apply_llm_config
from ..logging_utils import configure_logging, get_logger, log_event
from ..settings import load_config
from .toolkit import ToolRegistry


class LanguageControlMcpServer:
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or load_config()
        self.backend = build_backend(self.config)
        self.registry = ToolRegistry(self.backend, self.config)
        self.initialized = False
        self.logger = get_logger("mcp_server")
        log_event(
            self.logger,
            logging.INFO,
            "mcp_server.initialized",
            backend_mode=self.config["backend_mode"],
            robot_name=self.config.get("robot_name"),
        )

    def close(self) -> None:
        self.backend.close()

    def handle(self, message: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        method = message.get("method")
        msg_id = message.get("id")
        params = message.get("params", {})
        log_event(self.logger, logging.INFO, "mcp_server.message", method=method, request_id=msg_id)

        if method == "notifications/initialized":
            self.initialized = True
            log_event(self.logger, logging.INFO, "mcp_server.notifications.initialized")
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "protocolVersion": self.config["protocol_version"],
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": self.config["server_name"], "version": self.config["server_version"]},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": self.registry.list_tools()}}

        if method == "tools/call":
            tool_name = params["name"]
            arguments = params.get("arguments", {})
            log_event(self.logger, logging.INFO, "mcp_server.tool_dispatch", tool=tool_name, arguments=arguments)
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": self.registry.call_tool(tool_name, arguments),
            }

        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": {"code": -32601, "message": "Method not found: %s" % method},
        }

    def serve_forever(self) -> None:
        try:
            for raw_line in sys.stdin:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    message = json.loads(line)
                except json.JSONDecodeError:
                    continue
                response = self.handle(message)
                if response is not None:
                    sys.stdout.write(json.dumps(response, ensure_ascii=True) + "\n")
                    sys.stdout.flush()
        finally:
            self.close()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sagittarius language control MCP server")
    parser.add_argument("--backend", choices=["mock", "ros"], default=None, help="Override backend mode")
    return parser


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = build_arg_parser()
    return parser.parse_args(strip_ros_special_args(argv))


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)

    config = load_config()
    llm_status = apply_llm_config()
    if args.backend:
        config["backend_mode"] = args.backend
    log_file = os.environ.get("SGLC_MCP_SERVER_LOG_FILE")
    configure_logging("mcp_server", config["cache_dir"], "mcp_server.log", log_file=log_file, enable_stream=False)
    logger = get_logger("mcp_server")
    log_event(
        logger,
        logging.INFO,
        "main.llm_configuration",
        llm_config_loaded=llm_status.get("loaded"),
        llm_config_path=llm_status.get("path"),
    )
    server = LanguageControlMcpServer(config)
    server.serve_forever()


if __name__ == "__main__":
    main()

