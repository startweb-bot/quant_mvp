from __future__ import annotations

import base64
import hashlib
import hmac
import os
import smtplib
import time
from email.mime.text import MIMEText

import httpx
from dotenv import load_dotenv

from quant_mvp.signals.generator import SignalPayload


def compute_feishu_sign(timestamp: str, secret: str) -> str:
    string_to_sign = f"{timestamp}\n{secret}"
    hmac_code = hmac.new(string_to_sign.encode("utf-8"), digestmod=hashlib.sha256).digest()
    return base64.b64encode(hmac_code).decode("utf-8")


def build_feishu_payload(title: str, markdown_body: str, secret: str | None = None) -> dict[str, object]:
    payload: dict[str, object] = {
        "msg_type": "interactive",
        "card": {
            "header": {
                "title": {"tag": "plain_text", "content": title},
                "template": "blue",
            },
            "elements": [
                {"tag": "markdown", "content": markdown_body},
            ],
        },
    }
    if secret:
        ts = str(int(time.time()))
        payload["timestamp"] = ts
        payload["sign"] = compute_feishu_sign(ts, secret)
    return payload


def build_wecom_payload(markdown_body: str) -> dict[str, object]:
    return {
        "msg_type": "markdown",
        "msgtype": "markdown",
        "markdown": {"content": markdown_body},
    }


def build_telegram_payload(chat_id: str, markdown_body: str) -> dict[str, object]:
    return {
        "chat_id": chat_id,
        "text": markdown_body,
        "parse_mode": "Markdown",
        "disable_web_page_preview": True,
    }


def dispatch_markdown(
    title: str,
    markdown_body: str,
    dry_run: bool = False,
    http_client: httpx.Client | None = None,
) -> dict[str, str]:
    """Send any Markdown report/alert to configured webhook/SMTP channels loaded from environment."""
    load_dotenv()
    body = markdown_body
    results: dict[str, str] = {}

    feishu_url = os.getenv("FEISHU_WEBHOOK_URL", "").strip()
    feishu_secret = os.getenv("FEISHU_WEBHOOK_SECRET", "").strip() or None
    wecom_url = os.getenv("WECOM_WEBHOOK_URL", "").strip()
    tg_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    tg_chat = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    smtp_host = os.getenv("SMTP_HOST", "").strip()

    own_client = http_client is None
    client = http_client or httpx.Client(timeout=15.0)
    try:
        if feishu_url:
            if dry_run:
                results["feishu"] = "dry-run (configured)"
            else:
                resp = client.post(feishu_url, json=build_feishu_payload(title, body, feishu_secret))
                resp.raise_for_status()
                results["feishu"] = f"sent ({resp.status_code})"

        if wecom_url:
            if dry_run:
                results["wecom"] = "dry-run (configured)"
            else:
                resp = client.post(wecom_url, json=build_wecom_payload(body))
                resp.raise_for_status()
                results["wecom"] = f"sent ({resp.status_code})"

        if tg_token and tg_chat:
            if dry_run:
                results["telegram"] = "dry-run (configured)"
            else:
                url = f"https://api.telegram.org/bot{tg_token}/sendMessage"
                resp = client.post(url, json=build_telegram_payload(tg_chat, body))
                resp.raise_for_status()
                results["telegram"] = f"sent ({resp.status_code})"

        if smtp_host:
            if dry_run:
                results["email"] = "dry-run (configured)"
            else:
                _send_smtp_email(
                    host=smtp_host,
                    port=int(os.getenv("SMTP_PORT", "465")),
                    user=os.getenv("SMTP_USER", ""),
                    password=os.getenv("SMTP_PASSWORD", ""),
                    to_addr=os.getenv("SMTP_TO", ""),
                    subject=title,
                    body=body,
                )
                results["email"] = "sent"
    finally:
        if own_client:
            client.close()

    if not results:
        results["console"] = "no external webhooks configured in .env"
    return results


def dispatch_notifications(
    signal: SignalPayload,
    dry_run: bool = False,
    http_client: httpx.Client | None = None,
) -> dict[str, str]:
    """Send signal summary to any configured webhook/SMTP channels loaded from environment."""
    return dispatch_markdown(
        title=f"Quant MVP Signal ({signal.strategy_name})",
        markdown_body=signal.markdown_summary,
        dry_run=dry_run,
        http_client=http_client,
    )


def _send_smtp_email(
    host: str,
    port: int,
    user: str,
    password: str,
    to_addr: str,
    subject: str,
    body: str,
) -> None:
    msg = MIMEText(body, "plain", "utf-8")
    msg["Subject"] = subject
    msg["From"] = user
    msg["To"] = to_addr
    with smtplib.SMTP_SSL(host, port, timeout=15) as server:
        server.login(user, password)
        server.sendmail(user, [to_addr], msg.as_string())
