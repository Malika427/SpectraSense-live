
import hashlib, hmac, secrets, sqlite3
from datetime import datetime, timedelta, timezone
from fastapi import Depends, Header, HTTPException
from .db import connect

TOKEN_HOURS = 12
ITERATIONS = 310_000

def _now():
    return datetime.now(timezone.utc)

def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, ITERATIONS)
    return f"pbkdf2_sha256${ITERATIONS}${salt.hex()}${digest.hex()}"

def verify_password(password: str, encoded: str) -> bool:
    try:
        scheme, rounds, salt_hex, digest_hex = encoded.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        candidate = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"),
                                        bytes.fromhex(salt_hex), int(rounds))
        return hmac.compare_digest(candidate.hex(), digest_hex)
    except Exception:
        return False

def create_session(user_id: int) -> tuple[str, str]:
    token = secrets.token_urlsafe(40)
    expires = (_now() + timedelta(hours=TOKEN_HOURS)).isoformat()
    with connect() as con:
        con.execute("INSERT INTO auth_sessions(token_hash,user_id,expires_at,created_at) VALUES(?,?,?,?)",
                    (hashlib.sha256(token.encode()).hexdigest(), user_id, expires, _now().isoformat()))
        con.execute("UPDATE users SET failed_login_count=0,locked_until=NULL,last_login_at=? WHERE id=?",
                    (_now().isoformat(), user_id))
    return token, expires

def current_user(authorization: str | None = Header(default=None)):
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(401, "Authentication required. Sign in at /login.html.")
    token = authorization.split(" ", 1)[1].strip()
    token_hash = hashlib.sha256(token.encode()).hexdigest()
    with connect() as con:
        row = con.execute("""SELECT u.id,u.name,u.email,u.role,u.active,s.expires_at
          FROM auth_sessions s JOIN users u ON u.id=s.user_id
          WHERE s.token_hash=?""", (token_hash,)).fetchone()
        if not row:
            raise HTTPException(401, "Invalid session token.")
        if not row["active"]:
            con.execute("DELETE FROM auth_sessions WHERE token_hash=?", (token_hash,))
            raise HTTPException(401, "Account is inactive.")
        if datetime.fromisoformat(row["expires_at"]) <= _now():
            con.execute("DELETE FROM auth_sessions WHERE token_hash=?", (token_hash,))
            raise HTTPException(401, "Session expired. Sign in again.")
        return dict(row)

def require_roles(*roles):
    def dependency(user=Depends(current_user)):
        if user["role"] not in roles:
            raise HTTPException(403, f"Role not permitted. Required: {', '.join(roles)}.")
        return user
    return dependency

def audit(user_id: int | None, action: str, target_type: str, target_id: str | None, details: str = ""):
    with connect() as con:
        con.execute("INSERT INTO audit_log(user_id,action_type,target_type,target_id,occurred_at,details) VALUES(?,?,?,?,?,?)",
                    (user_id, action, target_type, target_id, _now().isoformat(), details))
