import hashlib
import io
import json
import unittest

from notes_mcp.catalog import default_catalog
from notes_mcp.main import serve
from notes_mcp.protocol import METHOD_NOT_FOUND, Server
from notes_mcp.tools import default_tools


def server() -> Server:
    return Server(default_catalog(), default_tools())


def call(method: str, params: dict[str, object] | None = None) -> dict[str, object]:
    reply = server().handle({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}})
    assert reply is not None
    return reply


def result(method: str, params: dict[str, object] | None = None) -> dict[str, object]:
    reply = call(method, params)
    value = reply["result"]
    assert isinstance(value, dict)
    return value


class HandshakeTest(unittest.TestCase):
    def test_initialize_advertises_skills_so_mcpfs_builds_the_skills_dir(self) -> None:
        caps = result("initialize")["capabilities"]
        assert isinstance(caps, dict)
        self.assertIn("io.modelcontextprotocol/skills", caps["extensions"])

    def test_skills_extension_sets_directory_read_because_mcpfs_panics_when_the_key_is_missing(self) -> None:
        caps = result("initialize")["capabilities"]
        assert isinstance(caps, dict)
        self.assertEqual(caps["extensions"]["io.modelcontextprotocol/skills"], {"directoryRead": False})

    def test_notifications_get_no_reply_or_mcpfs_would_read_a_stray_message(self) -> None:
        self.assertIsNone(server().handle({"jsonrpc": "2.0", "method": "notifications/initialized"}))

    def test_server_discover_is_rejected_so_mcpfs_falls_back_to_initialize(self) -> None:
        self.assertEqual(call("server/discover")["error"], {"code": METHOD_NOT_FOUND, "message": "unknown method server/discover"})


class ResourceTest(unittest.TestCase):
    def test_listed_size_matches_read_bytes_so_cat_shows_the_whole_file(self) -> None:
        listed = result("resources/list")["resources"]
        assert isinstance(listed, list)
        for entry in listed:
            contents = result("resources/read", {"uri": entry["uri"]})["contents"]
            assert isinstance(contents, list)
            self.assertEqual(entry["size"], len(contents[0]["text"].encode()))

    def test_unknown_resource_is_an_error_not_an_empty_file(self) -> None:
        self.assertIn("error", call("resources/read", {"uri": "notes://missing"}))


class SkillTest(unittest.TestCase):
    def test_manifest_digest_matches_served_bytes_or_mcpfs_refuses_the_open(self) -> None:
        skills = result("skills/list")["skills"]
        assert isinstance(skills, list)
        for entry in skills[0]["resources"]:
            contents = result("resources/read", {"uri": entry["uri"]})["contents"]
            assert isinstance(contents, list)
            text = contents[0]["text"]
            self.assertEqual(entry["digest"], "sha256:" + hashlib.sha256(text.encode()).hexdigest())
            self.assertEqual(entry["size"], len(text.encode()))


class ToolTest(unittest.TestCase):
    def test_add_returns_structured_sum(self) -> None:
        self.assertEqual(result("tools/call", {"name": "add", "arguments": {"a": 2, "b": 40}})["structuredContent"], {"sum": 42})

    def test_add_rejects_strings_so_the_tool_script_exits_nonzero(self) -> None:
        reply = result("tools/call", {"name": "add", "arguments": {"a": "2", "b": 40}})
        self.assertTrue(reply["isError"])

    def test_add_rejects_booleans_even_though_bool_is_an_int_in_python(self) -> None:
        self.assertTrue(result("tools/call", {"name": "add", "arguments": {"a": True, "b": 1}})["isError"])

    def test_word_count_counts_words_and_chars(self) -> None:
        self.assertEqual(result("tools/call", {"name": "word_count", "arguments": {"text": "files are tools"}})["structuredContent"], {"words": 3, "chars": 15})

    def test_shout(self) -> None:
        self.assertEqual(result("tools/call", {"name": "shout", "arguments": {"text": "mount"}})["structuredContent"], {"text": "MOUNT!"})

    def test_unknown_tool_is_a_protocol_error(self) -> None:
        self.assertIn("error", call("tools/call", {"name": "nope", "arguments": {}}))

    def test_every_listed_tool_declares_required_fields_present_in_properties(self) -> None:
        tools = result("tools/list")["tools"]
        assert isinstance(tools, list)
        for tool in tools:
            schema = tool["inputSchema"]
            self.assertTrue(set(schema["required"]) <= set(schema["properties"]))


class StdioTest(unittest.TestCase):
    def test_one_json_line_per_request_and_none_for_notifications(self) -> None:
        lines = io.StringIO('{"jsonrpc":"2.0","method":"notifications/initialized"}\n\n{"jsonrpc":"2.0","id":7,"method":"ping"}\n')
        out = io.StringIO()
        serve(server(), lines, out)
        self.assertEqual([json.loads(l) for l in out.getvalue().splitlines()], [{"jsonrpc": "2.0", "id": 7, "result": {}}])


if __name__ == "__main__":
    unittest.main()
