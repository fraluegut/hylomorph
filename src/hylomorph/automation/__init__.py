"""Hylomorph driven by another program: an AI model through MCP.

    hylomorph mcp     an MCP server on stdio, for Claude and other clients
    hylomorph serve   Hylomorph without a window, driven through `protocol`

The MCP server (mcp_server.py) does nothing itself: it sends commands to a
host inside Hylomorph (host.py) over a local socket (protocol.py). The host
is either the open window, once the user allows it (AI > Allow AI
Control), or a hidden one the MCP server starts and stops with itself.
Either way the commands run on the window's own paths (batch, stages,
progress, Cancel), so what a model does is what a user could do.
"""
