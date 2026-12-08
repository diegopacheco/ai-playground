import json
import os
import sys
import time

MODE = os.environ.get("FAKE_OMP_MODE", "ok")


def out(frame: dict[str, object]) -> None:
    sys.stdout.write(json.dumps(frame) + "\n")
    sys.stdout.flush()


if MODE == "no-ready":
    sys.stderr.write("Could not restore model\n")
    sys.exit(1)
out({"type": "ready", "protocolVersion": 1})
for line in sys.stdin:
    frame = json.loads(line)
    match frame["type"]:
        case "prompt":
            if MODE == "hang":
                time.sleep(30)
            out({"id": frame["id"], "type": "response", "command": "prompt", "success": True, "data": {}})
            out({"type": "agent_start"})
            out({"type": "message_update", "delta": "noise"})
            if MODE == "error":
                out({"type": "prompt_result", "id": frame["id"], "agentInvoked": True, "status": "error", "error": {"message": "not logged in to anthropic"}})
            else:
                out({"type": "prompt_result", "id": "other", "status": "completed"})
                out({"type": "prompt_result", "id": frame["id"], "agentInvoked": True, "status": "completed"})
            reply = json.dumps({"argv": sys.argv[1:], "cwd_files": os.listdir("."), "api_key": "ANTHROPIC_API_KEY" in os.environ, "prompt": frame["message"]})
        case "get_last_assistant_text":
            text = "" if MODE == "empty" else reply
            out({"id": frame["id"], "type": "response", "command": "get_last_assistant_text", "success": True, "data": {"text": text}})
