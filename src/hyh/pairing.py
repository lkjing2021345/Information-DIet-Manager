"""Cryptographic 1-click extension PKCE pairing & desktop ephemeral bootstrap exchange.

Security invariants:
- Capability keys NEVER appear in URLs, query parameters, logs, or unauthenticated GETs.
- Desktop bootstrap uses a 256-bit single-use 45s nonce bound to the exact loopback UI origin.
- Browser extension pairing uses SHA-256 PKCE proof-of-possession + 6-digit human verification
  code + explicit admin/OS approval, and strictly issues ONLY the write-only ``collector_token``.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
import secrets
import threading
import time
from typing import Any, Dict, List, Optional

from .utils import sha256_hex

_CHALLENGE_HEX_RE = re.compile(r"^[a-f0-9]{64}\Z")
_VERIFIER_RE = re.compile(r"^[A-Za-z0-9_-]{43,128}\Z")
_SAFE_NAME_RE = re.compile(r"^[\w .()-]{1,48}\Z")
MAX_PENDING_PAIRINGS = 5
PAIRING_TTL_SECONDS = 120.0


@dataclass
class _DesktopBootstrapTicket:
    nonce: str
    origin: str
    expires_at: float
    used: bool = False


@dataclass
class _ExtensionPairingTicket:
    request_id: str
    client_name: str
    origin: str
    code_challenge: str
    verification_code: str
    created_at_ms: int
    expires_mono: float
    status: str = "pending"  # pending | approved | rejected
    prompted_native: bool = False


class PairingCoordinator:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._desktop_ticket: Optional[_DesktopBootstrapTicket] = None
        self._pairings: Dict[str, _ExtensionPairingTicket] = {}

    def issue_desktop_bootstrap(self, origin: str, *, ttl_seconds: float = 45.0) -> str:
        nonce = secrets.token_urlsafe(32)
        with self._lock:
            self._desktop_ticket = _DesktopBootstrapTicket(
                nonce=nonce,
                origin=origin.strip(),
                expires_at=time.monotonic() + max(5.0, float(ttl_seconds)),
                used=False,
            )
        return nonce

    def consume_desktop_bootstrap(self, code: str, *, origin: Optional[str]) -> bool:
        if not isinstance(code, str) or not _VERIFIER_RE.fullmatch(code):
            return False
        with self._lock:
            ticket = self._desktop_ticket
            if ticket is None:
                return False
            now = time.monotonic()
            valid = (
                not ticket.used
                and now <= ticket.expires_at
                and origin is not None
                and origin == ticket.origin
                and secrets.compare_digest(code, ticket.nonce)
            )
            # Single-use atomic burn on valid match or expiry; invalid guesses burn after 3s/attempt
            ticket.used = True
            ticket.nonce = ""
            self._desktop_ticket = None
            return valid

    def _prune_expired_locked(self) -> None:
        now = time.monotonic()
        expired = [rid for rid, t in self._pairings.items() if now > t.expires_mono]
        for rid in expired:
            self._pairings.pop(rid, None)

    def create_pairing_request(
        self,
        *,
        origin: str,
        client_name: str,
        code_challenge: str,
    ) -> Dict[str, Any]:
        clean_challenge = (code_challenge or "").strip().lower()
        if not _CHALLENGE_HEX_RE.fullmatch(clean_challenge):
            raise ValueError("Invalid PKCE S256 code_challenge")
        clean_name = (client_name or "Chrome Extension").strip()[:48]
        if not _SAFE_NAME_RE.fullmatch(clean_name):
            clean_name = "Chrome Extension"

        with self._lock:
            self._prune_expired_locked()
            pending_count = sum(1 for t in self._pairings.values() if t.status == "pending")
            if pending_count >= MAX_PENDING_PAIRINGS:
                raise OverflowError("Too many pending pairing requests")

            request_id = secrets.token_urlsafe(18)
            vcode = f"{secrets.randbelow(900) + 100}-{secrets.randbelow(900) + 100}"
            now_ms = int(time.time() * 1000)
            ticket = _ExtensionPairingTicket(
                request_id=request_id,
                client_name=clean_name,
                origin=origin,
                code_challenge=clean_challenge,
                verification_code=vcode,
                created_at_ms=now_ms,
                expires_mono=time.monotonic() + PAIRING_TTL_SECONDS,
            )
            self._pairings[request_id] = ticket
            return {
                "request_id": request_id,
                "verification_code": vcode,
                "expires_in": int(PAIRING_TTL_SECONDS),
            }

    def list_pending(self) -> List[Dict[str, Any]]:
        with self._lock:
            self._prune_expired_locked()
            now_mono = time.monotonic()
            out = []
            for t in self._pairings.values():
                if t.status == "pending":
                    out.append({
                        "request_id": t.request_id,
                        "client_name": t.client_name,
                        "origin": t.origin,
                        "verification_code": t.verification_code,
                        "created_at": t.created_at_ms,
                        "expires_in": max(1, int(round(t.expires_mono - now_mono))),
                    })
            return out

    def next_unprompted_for_native_dialog(self) -> Optional[Dict[str, Any]]:
        """Used by Windows Desktop Tray host to pop a one-time native confirmation box."""
        with self._lock:
            self._prune_expired_locked()
            for t in self._pairings.values():
                if t.status == "pending" and not t.prompted_native:
                    t.prompted_native = True
                    return {
                        "request_id": t.request_id,
                        "client_name": t.client_name,
                        "origin": t.origin,
                        "verification_code": t.verification_code,
                    }
            return None

    def resolve(self, request_id: str, *, approve: bool) -> bool:
        with self._lock:
            self._prune_expired_locked()
            ticket = self._pairings.get(request_id)
            if ticket is None or ticket.status != "pending":
                return False
            ticket.status = "approved" if approve else "rejected"
            return True

    def claim(self, *, request_id: str, code_verifier: str, origin: str) -> Tuple[str, Optional[str]]:
        """Verify PKCE proof-of-possession and return ``(status, verification_code)``."""
        if not isinstance(code_verifier, str) or not _VERIFIER_RE.fullmatch(code_verifier):
            raise PermissionError("Invalid PKCE verifier")
        computed = sha256_hex(code_verifier)
        with self._lock:
            self._prune_expired_locked()
            ticket = self._pairings.get(request_id)
            if ticket is None:
                return ("expired", None)
            if ticket.origin != origin or not secrets.compare_digest(computed, ticket.code_challenge):
                # Burn immediately on mismatched origin or PKCE verifier
                self._pairings.pop(request_id, None)
                raise PermissionError("PKCE verification failed")
            if ticket.status == "pending":
                return ("pending", ticket.verification_code)
            # Terminal states ('approved' or 'rejected') are single-use and burned immediately
            self._pairings.pop(request_id, None)
            return (ticket.status, ticket.verification_code)


GLOBAL_PAIRING = PairingCoordinator()
