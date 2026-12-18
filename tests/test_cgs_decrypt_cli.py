"""Tests for the standalone offline recovery CLI: scripts/cgs_decrypt.py (§8)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import unicodedata
from pathlib import Path

from app.gpu import drive_crypto as dc
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "cgs_decrypt.py"


def _run_cli(
    standalone_script: Path,
    args: list[str],
    *,
    cwd: Path,
) -> subprocess.CompletedProcess[str]:
    """Run copied script from an isolated directory without repo/api on sys.path."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = ""
    # Do not pass -I because pytest runs inside .venv where cryptography is installed.
    # Instead, copy script into tmp_path and strip PYTHONPATH so api/ is unreachable.
    return subprocess.run(
        [sys.executable, str(standalone_script), *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _make_standalone(tmp_path: Path) -> Path:
    iso = tmp_path / "isolated_bin"
    iso.mkdir(exist_ok=True)
    dst = iso / "cgs_decrypt.py"
    shutil.copy2(SCRIPT_PATH, dst)
    return dst


def _write_key(path: Path, mk: bytes) -> Path:
    path.write_text(dc.format_key_file(mk), encoding="utf-8")
    return path


def _seal_arbitrary_meta_container(mk: bytes, meta: dict, payload: bytes) -> bytes:
    """Bypass validate_relpath to craft a valid-key container with malicious metadata for testing."""
    fk = os.urandom(32)
    salt = os.urandom(12)
    wrap_nonce = os.urandom(12)
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    hdr = dc.pack_header(
        key_id=dc.compute_key_id(mk),
        salt=salt,
        wrap_nonce=wrap_nonce,
        enc_meta_len=len(meta_bytes) + 16,
        enc_thumb_len=0,
        has_thumb=False,
    )
    wrap_key = dc.hkdf_sha256(mk, salt, dc.HKDF_INFO_WRAP)
    meta_key = dc.hkdf_sha256(fk, salt, dc.HKDF_INFO_META)
    chunk_key = dc.hkdf_sha256(fk, salt, dc.HKDF_INFO_CHUNK)
    w = AESGCM(wrap_key).encrypt(wrap_nonce, fk, hdr.raw_bytes)
    m = AESGCM(meta_key).encrypt(dc.ZERO_NONCE, meta_bytes, hdr.raw_bytes + b"meta")
    nonce, aad = dc._chunk_nonce_and_aad(hdr.raw_bytes, 0, is_final=True)
    b0 = AESGCM(chunk_key).encrypt(nonce, payload, aad)
    return hdr.raw_bytes + w + m + b0


# ---------------------------------------------------------------------------
# 1. Detached End-to-End Multi-Key inspect / verify / decrypt (§8 & §3.5)
# ---------------------------------------------------------------------------


def test_detached_multi_version_inspect_verify_decrypt(tmp_path: Path):
    script = _make_standalone(tmp_path)
    mk_v1 = bytes(range(32))  # §3.5 key
    mk_v2 = dc.generate_master_key()
    k1 = _write_key(tmp_path / "v1.key", mk_v1)
    k2 = _write_key(tmp_path / "v2.key", mk_v2)

    dl = tmp_path / "downloaded"
    (dl / "nested").mkdir(parents=True)

    # 1) Exact §3.5 empty output file (encrypted with v1)
    vec = dc.encrypt_bytes(
        b"",
        mk=mk_v1,
        cat="output",
        relpath="portraits/2026-12/notes.txt",
        mime="text/plain",
        extra_meta={"created_at": "2026-12-14T10:30:00Z"},
        _fk=bytes(range(32, 64)),
        _salt=bytes(range(64, 76)),
        _wrap_nonce=bytes(range(76, 88)),
    )
    (dl / "uuid-1.cgsenc").write_bytes(vec)

    # 2) Multi-chunk workflow encrypted with v2 (stored under arbitrary Drive UUID name)
    wf_payload = b'{"nodes":[' + (b'{"id":1},' * 10_000) + b'{"id":2}]}'
    (dl / "nested" / "uuid-2.cgsenc").write_bytes(
        dc.encrypt_bytes(wf_payload, mk=mk_v2, cat="workflow", relpath="sub/main.json", mime="application/json")
    )

    # 3) Warmup + input + archived + user categories
    (dl / "uuid-3.cgsenc").write_bytes(
        dc.encrypt_bytes(b"warmup-data", mk=mk_v2, cat="warmup", relpath="api/run.json", mime="application/json")
    )
    (dl / "uuid-4.cgsenc").write_bytes(
        dc.encrypt_bytes(b"input-bytes", mk=mk_v1, cat="input", relpath="ref.png", mime="image/png")
    )
    (dl / "uuid-5.cgsenc").write_bytes(
        dc.encrypt_bytes(b"archived-wf", mk=mk_v1, cat="archived", relpath="old.json", mime="application/json")
    )
    (dl / "uuid-6.cgsenc").write_bytes(
        dc.encrypt_bytes(b"user-cfg", mk=mk_v2, cat="user", relpath="default/comfy.templates.json", mime="application/json")
    )
    # Non-candidate unrelated file should be ignored during directory walk.
    (dl / "README.txt").write_text("ignore me", encoding="utf-8")

    # Inspect with BOTH keys
    p_insp = _run_cli(
        script,
        ["inspect", "--key-file", str(k1), "--key-file", str(k2), "--input", str(dl), "--json"],
        cwd=script.parent,
    )
    assert p_insp.returncode == 0, p_insp.stderr
    insp_data = json.loads(p_insp.stdout)
    assert insp_data["body_verified"] is False
    assert insp_data["counts"]["ok"] == 6
    assert insp_data["counts"]["missing_key"] == 0

    # Verify with BOTH keys (no disk writes)
    p_ver = _run_cli(
        script,
        ["verify", "--key-file", str(k1), "--key-file", str(k2), "--input", str(dl), "--json"],
        cwd=script.parent,
    )
    assert p_ver.returncode == 0, p_ver.stderr
    ver_data = json.loads(p_ver.stdout)
    assert ver_data["body_verified"] is True
    assert ver_data["counts"]["ok"] == 6

    # Decrypt into restored/
    restored = tmp_path / "restored"
    p_dec = _run_cli(
        script,
        [
            "decrypt",
            "--key-file",
            str(k1),
            "--key-file",
            str(k2),
            "--input",
            str(dl),
            "--output",
            str(restored),
            "--json",
        ],
        cwd=script.parent,
    )
    assert p_dec.returncode == 0, p_dec.stderr
    dec_data = json.loads(p_dec.stdout)
    assert dec_data["counts"]["ok"] == 6
    assert dec_data["manifest_path"] is None

    # Verify every category landed under its exact §2.1 plain root with exact bytes
    assert (restored / "output/portraits/2026-12/notes.txt").read_bytes() == b""
    assert (restored / "user/default/workflows/sub/main.json").read_bytes() == wf_payload
    assert (restored / "warmup/api/run.json").read_bytes() == b"warmup-data"
    assert (restored / "input/ref.png").read_bytes() == b"input-bytes"
    assert (restored / "workflows-archived/old.json").read_bytes() == b"archived-wf"
    assert (restored / "user/default/comfy.templates.json").read_bytes() == b"user-cfg"


# ---------------------------------------------------------------------------
# 2. inspect Does Not Claim Body Integrity; verify/decrypt Catch Corruption
# ---------------------------------------------------------------------------


def test_inspect_vs_verify_and_decrypt_on_corrupt_body(tmp_path: Path):
    script = _make_standalone(tmp_path)
    mk = dc.generate_master_key()
    kf = _write_key(tmp_path / "k.key", mk)

    sealed = bytearray(
        dc.encrypt_bytes(b"body-content-12345", mk=mk, cat="output", relpath="a.txt", mime="text/plain")
    )
    sealed[-3] ^= 0xFF  # Corrupt body GCM tag while keeping header intact
    enc_file = tmp_path / "bad_body.cgsenc"
    enc_file.write_bytes(bytes(sealed))

    # inspect authenticates header only and explicitly states body_verified=False
    p_insp = _run_cli(script, ["inspect", "--key-file", str(kf), "--input", str(enc_file)], cwd=script.parent)
    assert p_insp.returncode == 0
    assert "NOT verified" in p_insp.stdout

    # verify catches body corruption and returns non-zero
    p_ver = _run_cli(script, ["verify", "--key-file", str(kf), "--input", str(enc_file), "--json"], cwd=script.parent)
    assert p_ver.returncode == 1
    assert json.loads(p_ver.stdout)["counts"]["corrupt"] == 1

    # decrypt catches corruption, writes NO output file and leaves NO temp file
    out_dir = tmp_path / "out"
    p_dec = _run_cli(
        script,
        ["decrypt", "--key-file", str(kf), "--input", str(enc_file), "--output", str(out_dir), "--json"],
        cwd=script.parent,
    )
    assert p_dec.returncode == 1
    assert json.loads(p_dec.stdout)["counts"]["corrupt"] == 1
    assert not (out_dir / "output/a.txt").exists()
    if (out_dir / "output").exists():
        assert list((out_dir / "output").iterdir()) == []


# ---------------------------------------------------------------------------
# 3. Same-Path Multi-Output Disambiguation, Manifest & Case/NFC Collisions
# ---------------------------------------------------------------------------


def test_same_path_outputs_preserved_with_deterministic_suffix_and_manifest(tmp_path: Path):
    script = _make_standalone(tmp_path)
    mk = dc.generate_master_key()
    kf = _write_key(tmp_path / "k.key", mk)
    dl = tmp_path / "dl"
    dl.mkdir()

    b1 = b"first-render-image-bytes"
    b2 = b"second-render-image-bytes"
    c1 = dc.encrypt_bytes(b1, mk=mk, cat="output", relpath="2026-12/shot.png", mime="image/png")
    c2 = dc.encrypt_bytes(b2, mk=mk, cat="output", relpath="2026-12/shot.png", mime="image/png")
    (dl / "aaa.cgsenc").write_bytes(c1)
    (dl / "bbb.cgsenc").write_bytes(c2)

    out_dir = tmp_path / "out"
    p = _run_cli(
        script,
        ["decrypt", "--key-file", str(kf), "--input", str(dl), "--output", str(out_dir), "--json"],
        cwd=script.parent,
    )
    assert p.returncode == 0, p.stderr
    data = json.loads(p.stdout)
    assert data["counts"]["ok"] == 1
    assert data["counts"]["renamed_duplicates"] == 1
    assert data["manifest_path"] is not None

    c2_sha12 = hashlib.sha256(c2).hexdigest()[:12]
    p1 = out_dir / "output/2026-12/shot.png"
    p2 = out_dir / f"output/2026-12/shot__dup_{c2_sha12}.png"
    assert p1.read_bytes() == b1
    assert p2.read_bytes() == b2

    manifest = json.loads(Path(data["manifest_path"]).read_text(encoding="utf-8"))
    assert manifest["format"] == "CGS-RESTORE-MANIFEST-1"
    assert len(manifest["entries"]) == 1
    assert manifest["entries"][0]["logical_path"] == "output/2026-12/shot.png"
    assert manifest["entries"][0]["restored_relpath"] == f"output/2026-12/shot__dup_{c2_sha12}.png"


def test_case_nfc_nfd_and_non_output_collision_preserved_with_nonzero_exit(tmp_path: Path):
    script = _make_standalone(tmp_path)
    mk = dc.generate_master_key()
    kf = _write_key(tmp_path / "k.key", mk)
    dl = tmp_path / "dl"
    dl.mkdir()

    nfc = unicodedata.normalize("NFC", "Café/Shot.PNG")
    nfd = unicodedata.normalize("NFD", "café/shot.png")
    (dl / "1.cgsenc").write_bytes(dc.encrypt_bytes(b"img-nfc", mk=mk, cat="output", relpath=nfc, mime="image/png"))
    (dl / "2.cgsenc").write_bytes(dc.encrypt_bytes(b"img-nfd", mk=mk, cat="output", relpath=nfd, mime="image/png"))

    out_dir = tmp_path / "out"
    p = _run_cli(
        script,
        ["decrypt", "--key-file", str(kf), "--input", str(dl), "--output", str(out_dir), "--json"],
        cwd=script.parent,
    )
    assert p.returncode == 1
    data = json.loads(p.stdout)
    assert data["counts"]["ok"] == 1
    assert data["counts"]["conflicts"] == 1
    assert data["manifest_path"] is not None
    # Both files were preserved without overwriting either one.
    restored_files = [Path(it["restored_path"]) for it in data["items"] if "restored_path" in it]
    assert len(restored_files) == 2
    assert {f.read_bytes() for f in restored_files} == {b"img-nfc", b"img-nfd"}


# ---------------------------------------------------------------------------
# 4. Anti-Overwrite, Path Escape, Symlink Refusal, Missing Key & Legacy Isolation
# ---------------------------------------------------------------------------


def test_preexisting_file_not_overwritten_returns_nonzero(tmp_path: Path):
    script = _make_standalone(tmp_path)
    mk = dc.generate_master_key()
    kf = _write_key(tmp_path / "k.key", mk)

    enc = tmp_path / "f.cgsenc"
    enc.write_bytes(dc.encrypt_bytes(b"new-data", mk=mk, cat="output", relpath="keep.txt", mime="text/plain"))

    out_dir = tmp_path / "out"
    existing = out_dir / "output/keep.txt"
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"existing-precious-data")

    p = _run_cli(
        script,
        ["decrypt", "--key-file", str(kf), "--input", str(enc), "--output", str(out_dir), "--json"],
        cwd=script.parent,
    )
    assert p.returncode == 1
    data = json.loads(p.stdout)
    assert data["counts"]["conflicts"] == 1
    assert existing.read_bytes() == b"existing-precious-data"


def test_path_escape_and_symlinks_rejected(tmp_path: Path):
    script = _make_standalone(tmp_path)
    mk = dc.generate_master_key()
    kf = _write_key(tmp_path / "k.key", mk)

    # 1) Container with valid MK but malicious relpath="../escaped.txt"
    evil_payload = b"pwned"
    evil_meta = {
        "cat": "output",
        "relpath": "../escaped.txt",
        "plain_size": len(evil_payload),
        "plain_sha256": hashlib.sha256(evil_payload).hexdigest(),
        "mime": "text/plain",
    }
    evil_file = tmp_path / "evil.cgsenc"
    evil_file.write_bytes(_seal_arbitrary_meta_container(mk, evil_meta, evil_payload))

    out_dir = tmp_path / "out"
    p_evil = _run_cli(
        script,
        ["decrypt", "--key-file", str(kf), "--input", str(evil_file), "--output", str(out_dir), "--json"],
        cwd=script.parent,
    )
    assert p_evil.returncode == 1
    assert json.loads(p_evil.stdout)["counts"]["corrupt"] == 1
    assert not (out_dir / "escaped.txt").exists()
    assert not (tmp_path / "escaped.txt").exists()

    # 2) Symlink inside input directory rejected without following
    dl = tmp_path / "dl_sym"
    dl.mkdir()
    real_enc = tmp_path / "outside.cgsenc"
    real_enc.write_bytes(dc.encrypt_bytes(b"ok", mk=mk, cat="output", relpath="a.txt", mime="text/plain"))
    (dl / "link.cgsenc").symlink_to(real_enc)

    p_sym_in = _run_cli(
        script,
        ["decrypt", "--key-file", str(kf), "--input", str(dl), "--output", str(tmp_path / "out_sym"), "--json"],
        cwd=script.parent,
    )
    assert p_sym_in.returncode == 1
    assert json.loads(p_sym_in.stdout)["counts"]["conflicts"] == 1
    assert not (tmp_path / "out_sym/output/a.txt").exists()

    # 3) Symlink inside output directory rejected
    out_sym2 = tmp_path / "out_sym2"
    outside_target = tmp_path / "outside_dir"
    outside_target.mkdir()
    out_sym2.mkdir()
    (out_sym2 / "output").symlink_to(outside_target)

    p_sym_out = _run_cli(
        script,
        ["decrypt", "--key-file", str(kf), "--input", str(real_enc), "--output", str(out_sym2), "--json"],
        cwd=script.parent,
    )
    assert p_sym_out.returncode == 1
    assert json.loads(p_sym_out.stdout)["counts"]["conflicts"] == 1
    assert not (outside_target / "a.txt").exists()


def test_missing_key_unsupported_version_and_legacy_x25519_summary(tmp_path: Path):
    script = _make_standalone(tmp_path)
    mk_known = dc.generate_master_key()
    mk_missing = dc.generate_master_key()
    kf = _write_key(tmp_path / "known.key", mk_known)

    dl = tmp_path / "mixed"
    dl.mkdir()

    # Good file
    (dl / "01_good.cgsenc").write_bytes(
        dc.encrypt_bytes(b"good", mk=mk_known, cat="output", relpath="good.txt", mime="text/plain")
    )
    # Missing key file
    (dl / "02_missing.cgsenc").write_bytes(
        dc.encrypt_bytes(b"secret", mk=mk_missing, cat="output", relpath="miss.txt", mime="text/plain")
    )
    # Unknown version v9
    v9 = bytearray(dc.encrypt_bytes(b"x", mk=mk_known, cat="output", relpath="v9.txt", mime="text/plain"))
    struct.pack_into(">H", v9, 6, 9)
    (dl / "03_v9.cgsenc").write_bytes(bytes(v9))
    # Legacy X25519 experimental file
    (dl / "04_legacy.cgsenc").write_bytes(json.dumps({"scheme": "x25519-aes256gcm-v1"}).encode("utf-8"))
    # Corrupt garbage with .cgsenc suffix
    (dl / "05_garbage.cgsenc").write_bytes(b"not-a-valid-container")

    # Even with zero key files, inspect still reports key_id for missing keys.
    p_nokey = _run_cli(script, ["inspect", "--input", str(dl), "--json"], cwd=script.parent)
    assert p_nokey.returncode == 1
    nokey_data = json.loads(p_nokey.stdout)
    assert nokey_data["counts"]["missing_key"] == 2
    assert nokey_data["counts"]["unsupported_version"] == 1
    assert nokey_data["counts"]["legacy_x25519"] == 1
    assert nokey_data["counts"]["corrupt"] == 1

    # Decrypt with known.key restores the good file and reports all failures separately.
    out_dir = tmp_path / "out_mixed"
    p_dec = _run_cli(
        script,
        ["decrypt", "--key-file", str(kf), "--input", str(dl), "--output", str(out_dir), "--json"],
        cwd=script.parent,
    )
    assert p_dec.returncode == 1
    dec_data = json.loads(p_dec.stdout)
    assert dec_data["counts"] == {
        "ok": 1,
        "renamed_duplicates": 0,
        "missing_key": 1,
        "corrupt": 1,
        "unsupported_version": 1,
        "legacy_x25519": 1,
        "conflicts": 0,
    }
    miss_item = next(it for it in dec_data["items"] if it["status"] == "missing_key")
    assert miss_item["key_id"] == dc.key_id_hex(mk_missing)
    assert (out_dir / "output/good.txt").read_bytes() == b"good"


def test_cli_forbids_plaintext_key_flag_and_requires_key_file_for_verify_decrypt(tmp_path: Path):
    script = _make_standalone(tmp_path)
    dummy = tmp_path / "x.cgsenc"
    dummy.write_bytes(b"")

    # Plaintext --key flag must be rejected by argparse (exit 2).
    p_bad_flag = _run_cli(
        script,
        ["verify", "--key", "00" * 32, "--input", str(dummy)],
        cwd=script.parent,
    )
    assert p_bad_flag.returncode == 2

    # verify/decrypt without --key-file must exit 2.
    p_no_kf = _run_cli(script, ["verify", "--input", str(dummy)], cwd=script.parent)
    assert p_no_kf.returncode == 2
    p_no_kf2 = _run_cli(
        script,
        ["decrypt", "--input", str(dummy), "--output", str(tmp_path / "out")],
        cwd=script.parent,
    )
    assert p_no_kf2.returncode == 2

    # Symlink key file must be rejected (exit 2).
    real_kf = _write_key(tmp_path / "real.key", dc.generate_master_key())
    sym_kf = tmp_path / "sym.key"
    sym_kf.symlink_to(real_kf)
    p_sym_kf = _run_cli(
        script,
        ["verify", "--key-file", str(sym_kf), "--input", str(dummy)],
        cwd=script.parent,
    )
    assert p_sym_kf.returncode == 2
