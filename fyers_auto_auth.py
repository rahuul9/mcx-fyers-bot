"""Automated headless FYERS API v3 authentication with daily 06:30 AM IST token caching."""

from __future__ import annotations

import base64
import json
import logging
import os
import time
import urllib.parse
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import pyotp
import requests
from dotenv import load_dotenv
from fyers_apiv3 import fyersModel

IST = timezone(timedelta(hours=5, minutes=30), name="IST")
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CACHE_PATH = BASE_DIR / "token_cache.json"
DEFAULT_REDIRECT_URI = "https://trade.fyers.in/api-login/redirect-uri/index.html"

VAGATOR_BASE = "https://api-t2.fyers.in/vagator/v2"
FYERS_API_V3 = "https://api-t1.fyers.in/api/v3"

logger = logging.getLogger(__name__)


def load_env() -> None:
    """Load environment variables from local .env or parent workspace .env without overriding OS env."""
    for candidate in (BASE_DIR / ".env", BASE_DIR.parent / ".env"):
        if candidate.is_file():
            load_dotenv(dotenv_path=candidate, override=False)
            return
    load_dotenv(override=False)


def _current_cycle_start(now_ist: Optional[datetime] = None) -> datetime:
    """Return the most recent 06:30 AM IST boundary."""
    now = now_ist or datetime.now(IST)
    today_reset = now.replace(hour=6, minute=30, second=0, microsecond=0)
    if now >= today_reset:
        return today_reset
    return today_reset - timedelta(days=1)


def _decode_jwt_exp(token: str) -> Optional[int]:
    """Decode the `exp` claim from a JWT access token without external JWT dependencies."""
    try:
        parts = token.split(".")
        if len(parts) < 2:
            return None
        payload_b64 = parts[1] + "=" * (-len(parts[1]) % 4)
        payload = json.loads(base64.urlsafe_b64decode(payload_b64).decode("utf-8"))
        exp = payload.get("exp")
        return int(exp) if exp is not None else None
    except Exception:
        return None


def _is_cached_token_valid(cache_data: dict, app_id: str) -> bool:
    """Return True if cached token belongs to current post-06:30 IST cycle and is unexpired."""
    token = cache_data.get("access_token")
    if not token or cache_data.get("app_id") != app_id:
        return False

    cached_at_str = cache_data.get("cached_at")
    if not cached_at_str:
        return False

    try:
        cached_at = datetime.fromisoformat(cached_at_str)
        if cached_at.tzinfo is None:
            cached_at = cached_at.replace(tzinfo=IST)
    except ValueError:
        return False

    if cached_at < _current_cycle_start():
        return False

    exp = _decode_jwt_exp(token)
    if exp is not None and exp <= int(time.time()) + 60:
        return False

    return True


def _b64(value: str) -> str:
    return base64.b64encode(value.encode("utf-8")).decode("ascii")


def _extract_auth_code(url_or_response: dict) -> Optional[str]:
    """Extract auth_code query param from FYERS redirect URL."""
    url = url_or_response.get("Url") or url_or_response.get("url") or ""
    if not url:
        return None
    parsed = urllib.parse.urlparse(url)
    params = urllib.parse.parse_qs(parsed.query)
    codes = params.get("auth_code") or params.get("code")
    return codes[0] if codes else None


def _headless_login(
    app_id: str,
    secret_id: str,
    username: str,
    pin: str,
    totp_secret: str,
    redirect_uri: str = DEFAULT_REDIRECT_URI,
) -> str:
    """Perform full headless FYERS v3 login and return the access_token."""
    session = requests.Session()
    session.headers.update({"Content-Type": "application/json", "Accept": "application/json"})

    # 1. send_login_otp
    resp = session.post(
        f"{VAGATOR_BASE}/send_login_otp_v2",
        json={"fy_id": _b64(username), "app_id": "2"},
        timeout=20,
    )
    if resp.status_code != 200 or not resp.json().get("request_key"):
        resp = session.post(
            f"{VAGATOR_BASE}/send_login_otp",
            json={"fy_id": username, "app_id": "2"},
            timeout=20,
        )
    data = resp.json()
    request_key = data.get("request_key")
    if not request_key:
        raise RuntimeError(f"FYERS send_login_otp failed: {data}")

    # 2. verify_otp via pyotp (retry once if near 30s boundary)
    clean_secret = totp_secret.strip().replace(" ", "")
    totp = pyotp.TOTP(clean_secret)
    verify_data = {}
    for attempt in range(2):
        otp_code = totp.now()
        resp = session.post(
            f"{VAGATOR_BASE}/verify_otp",
            json={"request_key": request_key, "otp": otp_code},
            timeout=20,
        )
        verify_data = resp.json()
        if verify_data.get("request_key"):
            break
        if attempt == 0:
            time.sleep(2)
    request_key = verify_data.get("request_key")
    if not request_key:
        raise RuntimeError(f"FYERS verify_otp failed: {verify_data}")

    # 3. verify_pin
    resp = session.post(
        f"{VAGATOR_BASE}/verify_pin_v2",
        json={"request_key": request_key, "identity_type": "pin", "identifier": _b64(pin)},
        timeout=20,
    )
    if resp.status_code != 200 or not resp.json().get("data", {}).get("access_token"):
        resp = session.post(
            f"{VAGATOR_BASE}/verify_pin",
            json={"request_key": request_key, "identity_type": "pin", "identifier": pin},
            timeout=20,
        )
    pin_data = resp.json()
    login_token = pin_data.get("data", {}).get("access_token")
    if not login_token:
        raise RuntimeError(f"FYERS verify_pin failed: {pin_data}")

    # 4. Generate auth_code via /api/v3/token (headless equivalent of /api/v3/generate-authcode)
    app_prefix, _, app_type = app_id.partition("-")
    app_type = app_type or "100"
    auth_headers = {"Authorization": f"Bearer {login_token}"}
    token_payload = {
        "fyers_id": username,
        "app_id": app_prefix,
        "redirect_uri": redirect_uri,
        "appType": app_type,
        "code_challenge": "",
        "state": "mcx_bot_state",
        "scope": "",
        "nonce": "",
        "response_type": "code",
        "create_cookie": True,
    }
    resp = session.post(
        f"{FYERS_API_V3}/token",
        headers=auth_headers,
        json=token_payload,
        timeout=20,
    )
    authcode_data = resp.json()
    auth_code = _extract_auth_code(authcode_data)

    # Fallback: try /api/v3/generate-authcode directly if /token did not return Url
    if not auth_code:
        gen_url = f"{FYERS_API_V3}/generate-authcode"
        resp2 = session.get(
            gen_url,
            headers=auth_headers,
            params={
                "client_id": app_id,
                "redirect_uri": redirect_uri,
                "response_type": "code",
                "state": "mcx_bot_state",
            },
            allow_redirects=False,
            timeout=20,
        )
        location = resp2.headers.get("Location", "")
        if location:
            auth_code = _extract_auth_code({"Url": location})
        elif resp2.headers.get("content-type", "").startswith("application/json"):
            auth_code = _extract_auth_code(resp2.json())

    if not auth_code:
        raise RuntimeError(f"FYERS generate-authcode failed: {authcode_data}")

    # 5. Validate auth_code -> /api/v3/validate-authcode via Fyers SessionModel
    fyers_session = fyersModel.SessionModel(
        client_id=app_id,
        secret_key=secret_id,
        redirect_uri=redirect_uri,
        response_type="code",
        grant_type="authorization_code",
    )
    fyers_session.set_token(auth_code)
    token_resp = fyers_session.generate_token()
    access_token = token_resp.get("access_token")
    if not access_token:
        raise RuntimeError(f"FYERS validate-authcode failed: {token_resp}")

    return access_token


def get_access_token(
    force_refresh: bool = False,
    cache_path: Path = DEFAULT_CACHE_PATH,
) -> str:
    """Return a valid FYERS access_token, using token_cache.json unless past 06:30 AM IST."""
    load_env()
    app_id = os.environ["FYERS_APP_ID"].strip()
    secret_id = os.environ["FYERS_SECRET_ID"].strip()
    username = os.environ["FYERS_USERNAME"].strip()
    pin = os.environ["FYERS_PIN"].strip()
    totp_secret = os.environ["FYERS_TOTP_SECRET"].strip()
    redirect_uri = os.getenv("FYERS_REDIRECT_URI", DEFAULT_REDIRECT_URI).strip()

    if not force_refresh and cache_path.is_file():
        try:
            cache_data = json.loads(cache_path.read_text(encoding="utf-8"))
            if _is_cached_token_valid(cache_data, app_id):
                logger.info("Using cached FYERS access token from %s", cache_path)
                return cache_data["access_token"]
        except Exception as exc:
            logger.warning("Failed to read token cache (%s); re-authenticating.", exc)

    logger.info("Performing headless FYERS v3 login for %s", username)
    access_token = _headless_login(
        app_id=app_id,
        secret_id=secret_id,
        username=username,
        pin=pin,
        totp_secret=totp_secret,
        redirect_uri=redirect_uri,
    )

    now_ist = datetime.now(IST)
    cache_payload = {
        "app_id": app_id,
        "access_token": access_token,
        "cached_at": now_ist.isoformat(),
        "cycle_start": _current_cycle_start(now_ist).isoformat(),
    }
    cache_path.write_text(json.dumps(cache_payload, indent=2), encoding="utf-8")
    logger.info("Cached fresh FYERS access token to %s", cache_path)
    return access_token


def get_fyers_client(force_refresh: bool = False) -> fyersModel.FyersModel:
    """Return an authenticated FyersModel REST client."""
    load_env()
    app_id = os.environ["FYERS_APP_ID"].strip()
    token = get_access_token(force_refresh=force_refresh)
    return fyersModel.FyersModel(
        client_id=app_id,
        token=token,
        is_async=False,
        log_path=str(BASE_DIR),
    )


def get_ws_access_token(force_refresh: bool = False) -> str:
    """Return access token formatted for FyersDataSocket (`APPID:JWT`)."""
    load_env()
    app_id = os.environ["FYERS_APP_ID"].strip()
    token = get_access_token(force_refresh=force_refresh)
    return f"{app_id}:{token}"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    client = get_fyers_client()
    profile = client.get_profile()
    print("Profile status:", profile.get("s"), profile.get("message"))
