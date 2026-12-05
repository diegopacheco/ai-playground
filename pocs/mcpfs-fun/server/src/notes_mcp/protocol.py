import json
from collections.abc import Mapping

from notes_mcp import log
from notes_mcp.catalog import Catalog, Json
from notes_mcp.tools import Tool, ToolInputError

PROTOCOL_VERSION = "2025-11-25"
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
CAPABILITIES: Json = {
    "resources": {},
    "tools": {},
    "extensions": {"io.modelcontextprotocol/skills": {"directoryRead": False}},
}

logger = log.get(__name__)


class RpcError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


class Server:
    def __init__(self, catalog: Catalog, tools: tuple[Tool, ...]) -> None:
        self._catalog = catalog
        self._tools = {t.name: t for t in tools}

    def handle(self, request: Mapping[str, object]) -> Json | None:
        if "id" not in request:
            return None
        request_id = request["id"]
        log.bind_request(request_id)
        method = str(request.get("method", ""))
        params = request.get("params")
        logger.info("method=%s", method)
        try:
            result = self._dispatch(method, params if isinstance(params, Mapping) else {})
        except RpcError as e:
            logger.warning("method=%s error=%s", method, e)
            return {"jsonrpc": "2.0", "id": request_id, "error": {"code": e.code, "message": str(e)}}
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    def _dispatch(self, method: str, params: Mapping[str, object]) -> Json:
        match method:
            case "initialize":
                return {"protocolVersion": PROTOCOL_VERSION, "capabilities": CAPABILITIES, "serverInfo": {"name": "notes-mcp", "version": "0.1.0"}}
            case "ping":
                return {}
            case "resources/list":
                return {"resources": [r.listing() for r in self._catalog.resources]}
            case "resources/read":
                return self._read(params)
            case "skills/list":
                return {"skills": [s.manifest() for s in self._catalog.skills]}
            case "tools/list":
                return {"tools": [t.listing() for t in self._tools.values()]}
            case "tools/call":
                return self._call(params)
            case _:
                raise RpcError(METHOD_NOT_FOUND, f"unknown method {method}")

    def _read(self, params: Mapping[str, object]) -> Json:
        resource = self._catalog.find(str(params.get("uri", "")))
        if resource is None:
            raise RpcError(INVALID_PARAMS, f"unknown resource {params.get('uri')}")
        return {"contents": [resource.contents()]}

    def _call(self, params: Mapping[str, object]) -> Json:
        tool = self._tools.get(str(params.get("name", "")))
        if tool is None:
            raise RpcError(INVALID_PARAMS, f"unknown tool {params.get('name')}")
        arguments = params.get("arguments")
        try:
            output = tool.run(arguments if isinstance(arguments, Mapping) else {})
        except ToolInputError as e:
            return {"isError": True, "content": [{"type": "text", "text": str(e)}]}
        return {"content": [{"type": "text", "text": json.dumps(output)}], "structuredContent": output}
