#!/usr/bin/env bash
set -euo pipefail
exec mcpfs-fusefs mount stdio:// /mnt/mcp -- python3 -m notes_mcp.main
