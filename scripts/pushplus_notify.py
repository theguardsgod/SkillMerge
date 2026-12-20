#!/usr/bin/env python3
"""Lightweight PushPlus notification helper for SkillMerge experiments.

Reads token from (in priority order):
  1. --token CLI argument
  2. PUSHPLUS_TOKEN environment variable
  3. ~/.config/pushplus_token (chmod 600)

Never prints or logs the token. Fails gracefully with non-zero exit only if --strict is set.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

API_URL = "https://www.pushplus.plus/send"


def load_token(cli_token: str | None = None) -> str:
    if cli_token and cli_token.strip():
        return cli_token.strip()
    env_tok = os.environ.get("PUSHPLUS_TOKEN", "").strip()
    if env_tok:
        return env_tok
    cfg_path = Path.home() / ".config" / "pushplus_token"
    if cfg_path.is_file():
        tok = cfg_path.read_text(encoding="utf-8").strip()
        if tok:
            return tok
    raise RuntimeError("PushPlus token not found (set PUSHPLUS_TOKEN or ~/.config/pushplus_token)")


def send_pushplus(
    title: str,
    content: str,
    token: str | None = None,
    template: str = "markdown",
    channel: str = "wechat",
    topic: str | None = None,
    timeout: int = 15,
) -> dict:
    tok = load_token(token)
    payload: dict = {
        "token": tok,
        "title": title[:100],
        "content": content,
        "template": template,
        "channel": channel,
    }
    if topic:
        payload["topic"] = topic
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        API_URL,
        data=data,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8", errors="replace")
        return json.loads(body)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--title", required=True)
    ap.add_argument("--content", default=None, help="Message body (if omitted, reads stdin)")
    ap.add_argument("--template", default="markdown", choices=["html", "txt", "json", "markdown"])
    ap.add_argument("--channel", default="wechat")
    ap.add_argument("--topic", default=None)
    ap.add_argument("--token", default=None)
    ap.add_argument("--timeout", type=int, default=15)
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()

    body = args.content if args.content is not None else sys.stdin.read()
    try:
        res = send_pushplus(
            title=args.title,
            content=body,
            token=args.token,
            template=args.template,
            channel=args.channel,
            topic=args.topic,
            timeout=args.timeout,
        )
        ok = (res.get("code") == 200)
        print(json.dumps({"ok": ok, "code": res.get("code"), "msg": res.get("msg"), "data": res.get("data")}, ensure_ascii=False))
        if not ok and args.strict:
            sys.exit(1)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        if args.strict:
            sys.exit(1)


if __name__ == "__main__":
    main()
