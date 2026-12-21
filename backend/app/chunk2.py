
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form, Query
from pydantic import BaseModel, EmailStr, Field
from pathlib import Path
from datetime import datetime, timezone, timedelta
import hashlib, json, io, os, secrets, zipfile
import numpy as np
from .db import connect
from .auth import (hash_password, verify_password, create_session, current_user,
                   require_roles, audit)

router = APIRouter(prefix="/api/v2", tags=["Authentication and Dataset Workspace"])
ROOT = Path(__file__).resolve().parents[2]
SAMPLE_DIR = ROOT / "data" / "labeled_samples"
SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
ROLES = {"operator", "researcher", "administrator"}

def now():
    return datetime.now(timezone.utc).isoformat()

class RegisterBody(BaseModel):
    name: str = Field(min_length=2, max_length=100)
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)
    role: str = Field(pattern="^(operator|researcher|administrator)$")

class LoginBody(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=128)

class AdminUserBody(BaseModel):
    name: str = Field(min_length=2, max_length=100)
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)
    role: str = Field(pattern="^(operator|researcher|administrator)$")

class RoleBody(BaseModel):
    role: str = Field(pattern="^(operator|researcher|administrator)$")
    active: bool | None = None

class LabelBody(BaseModel):
    label: str = Field(min_length=1, max_length=100)
    snr_db: float | None = Field(default=None, ge=-100, le=100)
    source: str | None = Field(default=None, max_length=250)

@router.post("/auth/register")
def register(body: RegisterBody):
    # BEGIN IMMEDIATE serializes concurrent first-admin registrations. Exactly one
    # administrator can claim the one-time bootstrap slot.
    with connect() as con:
        con.execute("BEGIN IMMEDIATE")
        exists = con.execute("SELECT id FROM users WHERE email=?", (body.email.lower(),)).fetchone()
        if exists:
            raise HTTPException(409, "An account with this email already exists.")

        bootstrap = con.execute(
            "SELECT setting_value FROM system_settings WHERE setting_key='first_admin_bootstrap_complete'"
        ).fetchone()
        if bootstrap is None:
            con.execute(
                "INSERT INTO system_settings(setting_key,setting_value) VALUES('first_admin_bootstrap_complete','0')"
            )
            bootstrap_complete = False
        else:
            bootstrap_complete = bootstrap['setting_value'] == '1'

        # Operators are active immediately. The first administrator is active
        # immediately; every later administrator and every researcher stays pending.
        is_first_admin = body.role == 'administrator' and not bootstrap_complete
        active = 1 if body.role == 'operator' or is_first_admin else 0
        cur = con.execute("""INSERT INTO users(name,email,password_hash,role,active,created_at,approval_status)
          VALUES(?,?,?,?,?,?,?)""", (body.name.strip(), body.email.lower(), hash_password(body.password),
                                  body.role, active, now(), 'approved' if active else 'pending'))
        uid = cur.lastrowid
        if is_first_admin:
            con.execute(
                "UPDATE system_settings SET setting_value='1' WHERE setting_key='first_admin_bootstrap_complete'"
            )

    audit(uid, "account_registered", "user", str(uid),
          f"Self-registration; requested role={body.role}; active={active}; first_admin={is_first_admin}")
    if is_first_admin:
        message = "First administrator registered successfully. Your account is active; you can now sign in."
    elif body.role == "operator":
        message = "Registration successful. You can now sign in as an operator."
    else:
        message = f"Registration received for {body.role}. An administrator must approve this account before sign-in."
    return {"message":message,"user_id":uid,"requested_role":body.role,
            "assigned_role":body.role,"active":bool(active),"approval_required":not bool(active),
            "first_administrator":bool(is_first_admin)}

@router.post("/auth/login")
def login(body: LoginBody):
    error_status = None
    error_message = None
    user_data = None
    with connect() as con:
        user = con.execute("SELECT * FROM users WHERE email=?", (body.email.lower(),)).fetchone()
        if not user:
            error_status, error_message = 401, "Email or password is incorrect."
        elif not user["active"]:
            approval = user["approval_status"] if "approval_status" in user.keys() else "pending"
            if approval == "denied":
                error_status, error_message = 403, (f"Your {user['role']} account was denied access by an administrator. "
                                                    "Please contact the project administrator if you believe this is a mistake.")
            else:
                error_status, error_message = 403, (f"Your {user['role']} account is awaiting administrator approval. "
                                                    "Please contact the project administrator.")
        elif user["locked_until"] and datetime.fromisoformat(user["locked_until"]) > datetime.now(timezone.utc):
            error_status, error_message = 423, "Account temporarily locked after repeated failed sign-in attempts."
        elif not verify_password(body.password, user["password_hash"]):
            failures = int(user["failed_login_count"]) + 1
            lock = (datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat() if failures >= 5 else None
            con.execute("UPDATE users SET failed_login_count=?,locked_until=? WHERE id=?",
                        (failures, lock, user["id"]))
            error_status, error_message = 401, "Email or password is incorrect."
        else:
            user_data = dict(user)
    if error_status:
        raise HTTPException(error_status, error_message)
    token, expires = create_session(user_data["id"])
    audit(user_data["id"], "login", "user", str(user_data["id"]))
    return {"access_token":token,"token_type":"bearer","expires_at":expires,
            "user":{"id":user_data["id"],"name":user_data["name"],"email":user_data["email"],"role":user_data["role"]}}

class ResetBody(BaseModel):
    email: EmailStr
    new_password: str = Field(min_length=8, max_length=128)
    key: str = Field(min_length=8, max_length=128)

@router.post("/auth/reset-with-key")
def reset_with_key(body: ResetBody):
    # Owner-only recovery: active only while SPECTRASENSE_RESET_KEY is set
    # in the hosting environment. Remove that variable after use.
    expected = os.environ.get("SPECTRASENSE_RESET_KEY", "")
    if not expected or not secrets.compare_digest(body.key, expected):
        raise HTTPException(404, "Not found.")
    with connect() as con:
        user = con.execute("SELECT id FROM users WHERE email=?",
                           (body.email.lower(),)).fetchone()
        if not user:
            raise HTTPException(404, "No account with this email.")
        con.execute("""UPDATE users SET password_hash=?, active=1,
          approval_status='approved', failed_login_count=0, locked_until=NULL
          WHERE id=?""", (hash_password(body.new_password), user["id"]))
    return {"message": "Password reset. You can now sign in."}

@router.post("/auth/logout")
def logout(user=Depends(current_user), authorization: str = __import__("fastapi").Header(...)):
    token = authorization.split(" ", 1)[1].strip() if authorization.lower().startswith("bearer ") else ""
    token_hash = hashlib.sha256(token.encode()).hexdigest()
    with connect() as con:
        con.execute("DELETE FROM auth_sessions WHERE token_hash=?", (token_hash,))
    audit(user["id"], "logout", "user", str(user["id"]))
    return {"message":"Session revoked."}

@router.get("/auth/me")
def me(user=Depends(current_user)):
    return {k:user[k] for k in ("id","name","email","role","active","expires_at")}

@router.get("/admin/users")
def list_users(admin=Depends(require_roles("administrator"))):
    with connect() as con:
        rows=con.execute("SELECT id,name,email,role,active,approval_status,failed_login_count,locked_until,created_at,last_login_at FROM users ORDER BY id").fetchall()
    return [dict(r) for r in rows]

@router.post("/admin/users")
def create_user(body: AdminUserBody, admin=Depends(require_roles("administrator"))):
    with connect() as con:
        if con.execute("SELECT id FROM users WHERE email=?", (body.email.lower(),)).fetchone():
            raise HTTPException(409,"Email already exists.")
        cur=con.execute("INSERT INTO users(name,email,password_hash,role,created_at,approval_status) VALUES(?,?,?,?,?,?)",
                        (body.name.strip(),body.email.lower(),hash_password(body.password),body.role,now(),'approved'))
        uid=cur.lastrowid
    audit(admin["id"],"user_created","user",str(uid),f"role={body.role}")
    return {"id":uid,"name":body.name,"email":body.email.lower(),"role":body.role,"active":True}

@router.patch("/admin/users/{user_id}")
def update_user(user_id:int, body:RoleBody, admin=Depends(require_roles("administrator"))):
    if user_id == admin["id"] and body.active is False:
        raise HTTPException(400,"You cannot deactivate your own active administrator account.")
    with connect() as con:
        row=con.execute("SELECT id FROM users WHERE id=?",(user_id,)).fetchone()
        if not row: raise HTTPException(404,"User not found.")
        con.execute("UPDATE users SET role=?,active=COALESCE(?,active) WHERE id=?",
                    (body.role, None if body.active is None else int(body.active), user_id))
        if body.active is True:
            con.execute("UPDATE users SET approval_status='approved' WHERE id=?", (user_id,))
        if body.active is False:
            con.execute("DELETE FROM auth_sessions WHERE user_id=?",(user_id,))
    audit(admin["id"],"user_updated","user",str(user_id),f"role={body.role}; active={body.active}")
    return {"id":user_id,"role":body.role,"active":body.active}

@router.get("/admin/approval-requests")
def approval_requests(admin=Depends(require_roles("administrator"))):
    """Pending access requests for the administrator notification panel:
    researcher and later administrator registrations awaiting a decision."""
    with connect() as con:
        rows=con.execute("""SELECT id,name,email,role,active,approval_status,created_at
          FROM users WHERE approval_status='pending' ORDER BY created_at, id""").fetchall()
    return [dict(r) for r in rows]

@router.post("/admin/users/{user_id}/approve")
def approve_user(user_id:int, admin=Depends(require_roles("administrator"))):
    with connect() as con:
        row=con.execute("SELECT id,role,approval_status FROM users WHERE id=?", (user_id,)).fetchone()
        if not row: raise HTTPException(404,"User not found.")
        if row["approval_status"] == "approved":
            raise HTTPException(400,"This account is already approved and active.")
        con.execute("""UPDATE users SET active=1, approval_status='approved',
          failed_login_count=0, locked_until=NULL WHERE id=?""", (user_id,))
    audit(admin["id"],"account_approved","user",str(user_id),f"Access granted; role={row['role']}")
    return {"id":user_id,"active":True,"approval_status":"approved"}

@router.post("/admin/users/{user_id}/deny")
def deny_user(user_id:int, admin=Depends(require_roles("administrator"))):
    if user_id == admin["id"]:
        raise HTTPException(400,"You cannot deny your own administrator account.")
    with connect() as con:
        row=con.execute("SELECT id,role,approval_status FROM users WHERE id=?", (user_id,)).fetchone()
        if not row: raise HTTPException(404,"User not found.")
        con.execute("UPDATE users SET active=0, approval_status='denied' WHERE id=?", (user_id,))
        con.execute("DELETE FROM auth_sessions WHERE user_id=?", (user_id,))
    audit(admin["id"],"account_denied","user",str(user_id),f"Access denied; role={row['role']}")
    return {"id":user_id,"active":False,"approval_status":"denied"}

@router.post("/dataset/samples")
async def upload_labeled_sample(
    file: UploadFile = File(...),
    label: str = Form(..., min_length=1, max_length=100),
    snr_db: float | None = Form(default=None),
    source: str = Form(..., min_length=1, max_length=250),
    user=Depends(require_roles("researcher","administrator"))
):
    if not file.filename or Path(file.filename).suffix.lower() != ".npz":
        raise HTTPException(415,"Only .npz archives containing an 'iq_samples' array are accepted. CSV metadata is not I/Q.")
    payload=await file.read()
    if len(payload)>100*1024*1024:
        raise HTTPException(413,"Upload exceeds the 100 MiB limit.")
    try:
        with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
            if "iq_samples" not in archive.files:
                raise ValueError("Required array 'iq_samples' is missing.")
            iq=np.asarray(archive["iq_samples"])
            if iq.dtype.kind not in "fc" or iq.ndim not in (1,2) or iq.size < 16:
                raise ValueError("'iq_samples' must be a 1D or 2D numeric complex/float array with at least 16 values.")
            if not np.isfinite(iq).all():
                raise ValueError("'iq_samples' contains NaN or infinite values.")
            shape=list(iq.shape); count=int(iq.size); dtype=str(iq.dtype)
            # Save a normalized, pickle-free archive to avoid preserving unrelated embedded objects.
            clean=io.BytesIO(); np.savez_compressed(clean, iq_samples=iq)
    except Exception as exc:
        raise HTTPException(422,f"Invalid I/Q archive: {exc}")
    sample_id=None
    safe_name=f"sample_{secrets.token_hex(8)}.npz"
    target=SAMPLE_DIR/safe_name
    target.write_bytes(clean.getvalue())
    try:
        with connect() as con:
            cur=con.execute("""INSERT INTO dataset_samples(file_name,stored_path,label,snr_db,source,labeler_id,
              sample_count,sample_shape,created_at) VALUES(?,?,?,?,?,?,?,?,?)""",
              (file.filename,target.relative_to(ROOT).as_posix(),label.strip(),snr_db,source.strip(),
               user["id"],count,json.dumps(shape),now()))
            sample_id=cur.lastrowid
        audit(user["id"],"dataset_upload","dataset_sample",str(sample_id),
              f"file={file.filename}; samples={count}; dtype={dtype}; shape={shape}")
    except Exception:
        target.unlink(missing_ok=True)
        raise
    return {"id":sample_id,"file_name":file.filename,"label":label,"snr_db":snr_db,
            "source":source,"sample_count":count,"sample_shape":shape,"dtype":dtype,
            "review_status":"pending_review"}

@router.get("/dataset/samples")
def list_samples(limit:int=Query(200,ge=1,le=1000),offset:int=Query(0,ge=0),
                 user=Depends(require_roles("researcher","administrator"))):
    with connect() as con:
        rows=con.execute("""SELECT s.id,s.file_name,s.label,s.snr_db,s.source,s.labeler_id,
          l.name labeler_name,s.reviewer_id,r.name reviewer_name,s.reviewed_at,
          s.sample_count,s.sample_shape,s.created_at,s.active
          FROM dataset_samples s JOIN users l ON l.id=s.labeler_id
          LEFT JOIN users r ON r.id=s.reviewer_id WHERE s.active=1
          ORDER BY s.id DESC LIMIT ? OFFSET ?""",(limit,offset)).fetchall()
    return [dict(r) for r in rows]

@router.patch("/dataset/samples/{sample_id}")
def correct_sample(sample_id:int, body:LabelBody,
                   user=Depends(require_roles("researcher","administrator"))):
    with connect() as con:
        row=con.execute("SELECT id,labeler_id FROM dataset_samples WHERE id=? AND active=1",(sample_id,)).fetchone()
        if not row: raise HTTPException(404,"Active dataset sample not found.")
        if row["labeler_id"] == user["id"]:
            raise HTTPException(403,"A different team member must review this sample; the labeler cannot approve their own label.")
        con.execute("""UPDATE dataset_samples SET label=?,snr_db=?,source=?,
          reviewer_id=?,reviewed_at=? WHERE id=?""",
          (body.label.strip(),body.snr_db,body.source or "unspecified",user["id"],now(),sample_id))
    audit(user["id"],"dataset_label_corrected","dataset_sample",str(sample_id),
          f"label={body.label}; reviewer recorded")
    return {"id":sample_id,"label":body.label,"reviewer_id":user["id"],"reviewed_at":now()}

@router.get("/dataset/export")
def export_dataset(user=Depends(require_roles("researcher","administrator"))):
    with connect() as con:
        rows=con.execute("""SELECT id,stored_path,label,snr_db,source,labeler_id,reviewer_id,
          reviewed_at,sample_count,sample_shape FROM dataset_samples WHERE active=1 ORDER BY id""").fetchall()
    if not rows: raise HTTPException(404,"No uploaded I/Q samples are available to export.")
    output=io.BytesIO()
    with zipfile.ZipFile(output,"w",zipfile.ZIP_DEFLATED) as zf:
        manifest=[]
        for row in rows:
            p=ROOT/row["stored_path"]
            if not p.exists(): continue
            zf.write(p, f"samples/{row['id']}.npz")
            manifest.append({k:row[k] for k in row.keys() if k!="stored_path"})
        zf.writestr("manifest.json",json.dumps(manifest,indent=2))
    from fastapi.responses import StreamingResponse
    audit(user["id"],"dataset_export","dataset","all",f"sample_count={len(rows)}")
    return StreamingResponse(io.BytesIO(output.getvalue()),media_type="application/zip",
       headers={"Content-Disposition":"attachment; filename=spectrasense_labeled_dataset.zip"})

@router.get("/admin/audit")
def audit_report(limit:int=Query(200,ge=1,le=1000), admin=Depends(require_roles("administrator"))):
    with connect() as con:
        rows=con.execute("""SELECT a.id,a.action_type,a.target_type,a.target_id,a.occurred_at,
          a.details,u.name actor,u.email FROM audit_log a LEFT JOIN users u ON u.id=a.user_id
          ORDER BY a.id DESC LIMIT ?""",(limit,)).fetchall()
    return [dict(r) for r in rows]
