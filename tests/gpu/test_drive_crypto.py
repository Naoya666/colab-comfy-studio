"""Unit tests for api/app/gpu/drive_crypto.py (.cgsenc v1 container protocol)."""

from __future__ import annotations

import hashlib
import io
import json
import os
import random
import struct
import subprocess
import sys
import tracemalloc
import unicodedata
from pathlib import Path

import pytest
from app.gpu import drive_crypto as dc
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

# ---------------------------------------------------------------------------
# 1. Exact §3.5 Empty-File Test Vector
# ---------------------------------------------------------------------------


def test_spec_section_3_5_empty_file_vector():
    """Exact byte-for-byte reproduction of DRIVE_CLIENT_SIDE_ENCRYPTION.md §3.5."""
    mk = bytes(range(32))
    fk = bytes(range(32, 64))
    salt = bytes(range(64, 76))
    wrap_nonce = bytes(range(76, 88))

    assert dc.key_id_hex(mk) == "2c72481f53d63ca878a8a8d0eba7916c"

    sealed = dc.encrypt_bytes(
        b"",
        mk=mk,
        cat="output",
        relpath="portraits/2026-12/notes.txt",
        mime="text/plain",
        extra_meta={"created_at": "2026-12-14T10:30:00Z"},
        _fk=fk,
        _salt=salt,
        _wrap_nonce=wrap_nonce,
    )

    assert len(sealed) == 353
    assert hashlib.sha256(sealed).hexdigest() == (
        "7c813f9466bf1cac1e89c5b2c1dbff57427c69ddd02962f3a00c2209ce81862e"
    )

    keyring = {dc.compute_key_id(mk): mk}
    opened, plain = dc.decrypt_bytes(sealed, keyring)
    assert plain == b""
    assert opened.header.key_id_hex == "2c72481f53d63ca878a8a8d0eba7916c"
    assert opened.header.flags == 0
    assert opened.header.has_thumb is False
    assert opened.thumb_webp is None
    assert opened.metadata.cat == "output"
    assert opened.metadata.relpath == "portraits/2026-12/notes.txt"
    assert opened.metadata.filename == "notes.txt"
    assert opened.metadata.workspace_relpath == "output/portraits/2026-12/notes.txt"
    assert opened.metadata.plain_size == 0
    assert opened.expected_file_length == 353
    assert opened.chunk_count == 1


# ---------------------------------------------------------------------------
# 2. Boundary Sizes & 100 MiB Streaming Bounded-Memory Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("size", "expected_chunks"),
    [
        (0, 1),
        (1, 1),
        (65_535, 1),
        (65_536, 1),
        (65_537, 2),
        (2 * 65_536, 2),
        (3 * 65_536 + 17, 4),
    ],
)
def test_boundary_sizes_roundtrip(size: int, expected_chunks: int):
    mk = dc.generate_master_key()
    keyring = {dc.key_id_hex(mk): mk}
    rng = random.Random(size + 42)
    payload = rng.randbytes(size)

    sealed = dc.encrypt_bytes(
        payload,
        mk=mk,
        cat="output",
        relpath=f"batch/size_{size}.bin",
        mime="application/octet-stream",
    )
    opened, recovered = dc.decrypt_bytes(sealed, keyring)
    assert recovered == payload
    assert opened.chunk_count == expected_chunks
    assert opened.expected_file_length == len(sealed)
    assert len(sealed) == opened.header.data_offset + size + 16 * expected_chunks


def test_100_mib_streaming_encrypt_and_decrypt_bounded_memory(tmp_path: Path):
    """100 MiB streaming seal + verify + decrypt must keep Python heap bounded well below file size."""
    mk = dc.generate_master_key()
    keyring = {dc.compute_key_id(mk): mk}
    total_bytes = 100 * 1024 * 1024
    block = os.urandom(1024 * 1024)  # 1 MiB reusable pattern

    src = tmp_path / "big.bin"
    enc = tmp_path / "big.cgsenc"
    dec = tmp_path / "big.restored.bin"

    expected_sha = hashlib.sha256()
    with src.open("wb") as fh:
        for i in range(100):
            # Vary first 4 bytes per MiB so chunks are distinct
            chunk = i.to_bytes(4, "big") + block[4:]
            fh.write(chunk)
            expected_sha.update(chunk)
    expected_hex = expected_sha.hexdigest()

    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        res = dc.encrypt_file(
            src,
            enc,
            mk=mk,
            cat="output",
            relpath="videos/big.bin",
            mime="application/octet-stream",
        )
        _, enc_peak = tracemalloc.get_traced_memory()

        assert res.metadata.plain_size == total_bytes
        assert res.metadata.plain_sha256 == expected_hex
        assert res.cipher_size == enc.stat().st_size

        tracemalloc.reset_peak()
        opened = dc.decrypt_file(enc, keyring, dst_path=dec)
        _, dec_peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert opened.metadata.plain_size == total_bytes
    assert opened.metadata.plain_sha256 == expected_hex
    assert dec.stat().st_size == total_bytes
    # Streaming heap peak should stay tiny (< 16 MiB for a 100 MiB file).
    assert enc_peak < 16 * 1024 * 1024
    assert dec_peak < 16 * 1024 * 1024

    actual_sha = hashlib.sha256()
    with dec.open("rb") as fh:
        while True:
            piece = fh.read(256 * 1024)
            if not piece:
                break
            actual_sha.update(piece)
    assert actual_sha.hexdigest() == expected_hex


# ---------------------------------------------------------------------------
# 3. Thumbnails (With / Without, Degrade / Omit, Pixel Limit)
# ---------------------------------------------------------------------------


def _make_png_bytes(width: int, height: int, *, noisy: bool = False) -> bytes:
    from PIL import Image

    if noisy:
        raw = os.urandom(width * height * 3)
        img = Image.frombytes("RGB", (width, height), raw)
    else:
        img = Image.new("RGB", (width, height), color=(42, 128, 220))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_thumbnail_generation_and_container_embedding(tmp_path: Path):
    mk = dc.generate_master_key()
    keyring = {dc.compute_key_id(mk): mk}
    png_bytes = _make_png_bytes(1024, 768)

    thumb = dc.generate_webp_thumbnail(png_bytes)
    assert thumb is not None
    assert 0 < len(thumb) <= dc.MAX_THUMB_PLAIN_BYTES
    assert thumb[:4] == b"RIFF" and thumb[8:12] == b"WEBP"

    sealed = dc.encrypt_bytes(
        png_bytes,
        mk=mk,
        cat="output",
        relpath="renders/shot.png",
        mime="image/png",
        thumb_webp=thumb,
    )
    opened, recovered = dc.decrypt_bytes(sealed, keyring)
    assert recovered == png_bytes
    assert opened.header.has_thumb is True
    assert opened.header.flags == dc.FLAG_HAS_THUMB
    assert opened.thumb_webp == thumb

    # Auto thumbnail disabled for workflow category even if auto_thumbnail=True.
    wf_src = tmp_path / "wf.png"
    wf_src.write_bytes(png_bytes)
    wf_enc = tmp_path / "wf.cgsenc"
    wf_res = dc.encrypt_file(
        wf_src,
        wf_enc,
        mk=mk,
        cat="workflow",
        relpath="demo.json",
        mime="image/png",
        auto_thumbnail=True,
    )
    assert wf_res.has_thumb is False


def test_thumbnail_degrades_or_omits_when_exceeding_limits():
    noisy = _make_png_bytes(600, 600, noisy=True)
    # Very tight cap forces quality/edge degradation.
    tight = dc.generate_webp_thumbnail(noisy, max_bytes=8 * 1024)
    assert tight is None or len(tight) <= 8 * 1024
    # Impossible cap (10 bytes) must omit thumbnail cleanly (return None).
    assert dc.generate_webp_thumbnail(noisy, max_bytes=10) is None
    # Pixel cap exceeded returns None without crashing.
    assert dc.generate_webp_thumbnail(noisy, max_pixels=100) is None
    # Corrupt image bytes return None gracefully.
    assert dc.generate_webp_thumbnail(b"not-an-image") is None


# ---------------------------------------------------------------------------
# 4. Non-Seekable Stream Sealing & Source Modification Detection
# ---------------------------------------------------------------------------


def test_encrypt_stream_non_seekable(tmp_path: Path):
    mk = dc.generate_master_key()
    keyring = {dc.compute_key_id(mk): mk}
    payload = os.urandom(150_000)

    class NonSeekableStream(io.RawIOBase):
        def __init__(self, data: bytes) -> None:
            self._buf = io.BytesIO(data)

        def seekable(self) -> bool:
            return False

        def readable(self) -> bool:
            return True

        def read(self, size: int = -1) -> bytes:
            return self._buf.read(size)

    dst = tmp_path / "streamed.cgsenc"
    res = dc.encrypt_stream(
        NonSeekableStream(payload),  # type: ignore[arg-type]
        dst,
        mk=mk,
        cat="input",
        relpath="ref/pose.bin",
        mime="application/octet-stream",
    )
    assert res.cipher_size == dst.stat().st_size
    opened, recovered = dc.decrypt_bytes(dst.read_bytes(), keyring)
    assert recovered == payload
    assert opened.metadata.cat == "input"
    assert opened.metadata.relpath == "ref/pose.bin"
    # No leftover snapshot or temp files.
    assert [p.name for p in tmp_path.iterdir()] == ["streamed.cgsenc"]


def test_encrypt_file_detects_mid_seal_source_modification(tmp_path: Path, monkeypatch):
    mk = dc.generate_master_key()
    src = tmp_path / "mutable.bin"
    dst = tmp_path / "mutable.cgsenc"
    src.write_bytes(b"A" * 100_000)

    real_seal = dc._seal_header_section

    def mutate_between_passes(*args, **kwargs):
        result = real_seal(*args, **kwargs)
        # Modify source file content (same length) right before pass 2 starts.
        src.write_bytes(b"B" * 100_000)
        return result

    monkeypatch.setattr(dc, "_seal_header_section", mutate_between_passes)
    with pytest.raises(dc.SourceChangedError):
        dc.encrypt_file(
            src,
            dst,
            mk=mk,
            cat="output",
            relpath="mutable.bin",
            mime="application/octet-stream",
        )
    assert not dst.exists()
    # Temp file cleaned up on failure.
    assert [p.name for p in tmp_path.iterdir()] == ["mutable.bin"]


def test_fresh_randomness_per_seal():
    mk = dc.generate_master_key()
    c1 = dc.encrypt_bytes(b"same", mk=mk, cat="workflow", relpath="a.json", mime="application/json")
    c2 = dc.encrypt_bytes(b"same", mk=mk, cat="workflow", relpath="a.json", mime="application/json")
    assert c1 != c2
    h1, h2 = dc.parse_header(c1), dc.parse_header(c2)
    assert h1.salt != h2.salt
    assert h1.wrap_nonce != h2.wrap_nonce


# ---------------------------------------------------------------------------
# 5. HTTP Range Normalization & Partial Decryption (§3.4)
# ---------------------------------------------------------------------------


def test_http_range_normalization_and_416():
    assert dc.parse_http_range(None, 100) is None
    assert dc.parse_http_range("items=0-10", 100) is None
    # Multi-range degrades to full 200 (None).
    assert dc.parse_http_range("bytes=0-10, 20-30", 100) is None

    assert dc.parse_http_range("bytes=0-0", 100) == dc.ByteRange(0, 0)
    assert dc.parse_http_range("bytes=10-20", 100) == dc.ByteRange(10, 20)
    assert dc.parse_http_range("bytes=90-", 100) == dc.ByteRange(90, 99)
    assert dc.parse_http_range("bytes=90-500", 100) == dc.ByteRange(90, 99)
    assert dc.parse_http_range("bytes=-10", 100) == dc.ByteRange(90, 99)
    assert dc.parse_http_range("bytes=-500", 100) == dc.ByteRange(0, 99)

    for bad_header, size in [
        ("bytes=0-0", 0),
        ("bytes=-1", 0),
        ("bytes=100-105", 100),
        ("bytes=50-40", 100),
        ("bytes=-0", 100),
        ("bytes=-", 100),
        ("bytes=abc-def", 100),
    ]:
        with pytest.raises(dc.RangeNotSatisfiableError) as exc_info:
            dc.parse_http_range(bad_header, size)
        assert exc_info.value.content_range == f"bytes */{size}"


def test_random_range_decryption_across_chunks():
    mk = dc.generate_master_key()
    keyring = {dc.compute_key_id(mk): mk}
    rng = random.Random(2026)
    payload = rng.randbytes(3 * dc.CHUNK_SIZE + 12_345)
    thumb = _make_png_bytes(64, 64)
    sealed = dc.encrypt_bytes(
        payload,
        mk=mk,
        cat="output",
        relpath="videos/clip.mp4",
        mime="video/mp4",
        thumb_webp=dc.generate_webp_thumbnail(thumb),
    )

    # Simulate VPS initial 64 KiB read -> parse_header -> exact prefix open
    prefix = sealed[: dc.INITIAL_HEADER_READ_BYTES]
    hdr = dc.parse_header(prefix)
    if hdr.data_offset > len(prefix):
        prefix = sealed[: hdr.data_offset]
    opened = dc.open_header(prefix, keyring, total_file_size=len(sealed))

    test_headers = [
        "bytes=0-0",
        "bytes=0-65535",
        "bytes=65535-65536",
        "bytes=65536-131071",
        f"bytes={len(payload) - 1}-",
        "bytes=-500",
        f"bytes=-{len(payload) + 99}",
    ]
    for _ in range(25):
        s = rng.randint(0, len(payload) - 1)
        e = rng.randint(s, min(len(payload) - 1, s + 2 * dc.CHUNK_SIZE))
        test_headers.append(f"bytes={s}-{e}")

    for rh in test_headers:
        br = dc.parse_http_range(rh, opened.metadata.plain_size)
        assert br is not None
        plan = dc.compute_cipher_range(opened, br)
        cipher_slice = sealed[plan.cipher_start : plan.cipher_end + 1]
        assert len(cipher_slice) == plan.cipher_length
        plain_out = b"".join(dc.iter_decrypt_cipher_range(io.BytesIO(cipher_slice), opened, plan))
        assert plain_out == payload[br.start : br.end + 1]

    # Short ciphertext slice must be rejected.
    plan = dc.compute_cipher_range(opened, dc.ByteRange(0, 100))
    short_slice = sealed[plan.cipher_start : plan.cipher_end]  # missing 1 byte
    with pytest.raises(dc.FormatError):
        list(dc.iter_decrypt_cipher_range(io.BytesIO(short_slice), opened, plan))

    # Trailing ciphertext byte in slice must be rejected.
    extra_slice = sealed[plan.cipher_start : plan.cipher_end + 1] + b"\x00"
    with pytest.raises(dc.FormatError):
        list(dc.iter_decrypt_cipher_range(io.BytesIO(extra_slice), opened, plan))

    # Bit-flip inside sliced chunk must fail AEAD auth before yielding.
    tampered = bytearray(sealed[plan.cipher_start : plan.cipher_end + 1])
    tampered[5] ^= 0x01
    with pytest.raises(dc.AuthenticationError):
        list(dc.iter_decrypt_cipher_range(io.BytesIO(bytes(tampered)), opened, plan))


# ---------------------------------------------------------------------------
# 6. Tampering, Framing, Wrong Key, Reordering, Truncation & Trailing Bytes
# ---------------------------------------------------------------------------


def test_header_validation_errors():
    mk = dc.generate_master_key()
    sealed = dc.encrypt_bytes(b"hello", mk=mk, cat="output", relpath="a.txt", mime="text/plain")

    # Truncated header
    with pytest.raises(dc.FormatError):
        dc.parse_header(sealed[:63])

    # Bad magic
    bad_magic = b"NOPE!!" + sealed[6:]
    with pytest.raises(dc.FormatError):
        dc.parse_header(bad_magic)

    # Unknown version
    bad_ver = bytearray(sealed)
    struct.pack_into(">H", bad_ver, 6, 2)
    with pytest.raises(dc.UnsupportedVersionError) as exc_info:
        dc.parse_header(bytes(bad_ver))
    assert exc_info.value.version == 2

    # Disallowed flags
    bad_flags = bytearray(sealed)
    struct.pack_into(">H", bad_flags, 8, 0x0002)
    with pytest.raises(dc.FormatError):
        dc.parse_header(bytes(bad_flags))

    # Wrong chunk_size
    bad_cs = bytearray(sealed)
    struct.pack_into(">I", bad_cs, 10, 32_768)
    with pytest.raises(dc.FormatError):
        dc.parse_header(bytes(bad_cs))

    # Non-zero reserved
    bad_res = bytearray(sealed)
    struct.pack_into(">H", bad_res, 62, 1)
    with pytest.raises(dc.FormatError):
        dc.parse_header(bytes(bad_res))

    # enc_meta_len out of bounds (too small & too large)
    for meta_len in (0, 16, dc.MAX_ENC_META_LEN + 1):
        bad_ml = bytearray(sealed)
        struct.pack_into(">I", bad_ml, 54, meta_len)
        with pytest.raises(dc.FormatError):
            dc.parse_header(bytes(bad_ml))

    # enc_thumb_len mismatch with flags
    bad_tl = bytearray(sealed)
    struct.pack_into(">I", bad_tl, 58, 32)  # flags=0 requires 0
    with pytest.raises(dc.FormatError):
        dc.parse_header(bytes(bad_tl))

    bad_tl2 = bytearray(sealed)
    struct.pack_into(">H", bad_tl2, 8, dc.FLAG_HAS_THUMB)
    struct.pack_into(">I", bad_tl2, 58, 0)  # flags=1 requires >=17
    with pytest.raises(dc.FormatError):
        dc.parse_header(bytes(bad_tl2))

    bad_tl3 = bytearray(sealed)
    struct.pack_into(">H", bad_tl3, 8, dc.FLAG_HAS_THUMB)
    struct.pack_into(">I", bad_tl3, 58, dc.MAX_ENC_THUMB_LEN + 1)
    with pytest.raises(dc.FormatError):
        dc.parse_header(bytes(bad_tl3))


def test_tampering_wrong_key_reordering_truncation_and_trailing():
    mk = dc.generate_master_key()
    other_mk = dc.generate_master_key()
    keyring = {dc.compute_key_id(mk): mk}
    payload = b"0" * dc.CHUNK_SIZE + b"1" * dc.CHUNK_SIZE + b"2" * 100
    thumb = dc.generate_webp_thumbnail(_make_png_bytes(32, 32))
    sealed = dc.encrypt_bytes(
        payload,
        mk=mk,
        cat="output",
        relpath="img.bin",
        mime="application/octet-stream",
        thumb_webp=thumb,
    )
    hdr = dc.parse_header(sealed)

    # Missing key
    with pytest.raises(dc.MissingKeyError) as exc_info:
        dc.decrypt_bytes(sealed, {dc.compute_key_id(other_mk): other_mk})
    assert exc_info.value.key_id_hex == hdr.key_id_hex

    # Tamper W (wrapped FK)
    t_w = bytearray(sealed)
    t_w[dc.HEADER_SIZE + 3] ^= 0xFF
    with pytest.raises(dc.AuthenticationError):
        dc.decrypt_bytes(bytes(t_w), keyring)

    # Tamper M (metadata)
    t_m = bytearray(sealed)
    t_m[hdr.meta_offset + 1] ^= 0x80
    with pytest.raises(dc.AuthenticationError):
        dc.decrypt_bytes(bytes(t_m), keyring)

    # Tamper T (thumbnail)
    t_t = bytearray(sealed)
    t_t[hdr.thumb_offset + 1] ^= 0x40
    with pytest.raises(dc.AuthenticationError):
        dc.decrypt_bytes(bytes(t_t), keyring)

    # Tamper B_0
    t_b0 = bytearray(sealed)
    t_b0[hdr.data_offset + 10] ^= 0x01
    with pytest.raises(dc.AuthenticationError):
        dc.decrypt_bytes(bytes(t_b0), keyring)

    # Reorder B_0 and B_1 (swap two full chunks)
    b0_start = hdr.data_offset
    b1_start = b0_start + dc.CIPHER_CHUNK_SIZE
    b2_start = b1_start + dc.CIPHER_CHUNK_SIZE
    reordered = (
        sealed[:b0_start]
        + sealed[b1_start:b2_start]
        + sealed[b0_start:b1_start]
        + sealed[b2_start:]
    )
    with pytest.raises(dc.AuthenticationError):
        dc.decrypt_bytes(reordered, keyring)

    # Truncation (drop last byte)
    with pytest.raises(dc.FormatError):
        dc.decrypt_bytes(sealed[:-1], keyring)

    # Truncation during stream decrypt (without upfront total_file_size)
    with pytest.raises(dc.FormatError):
        dc.decrypt_stream(io.BytesIO(sealed[:-1]), keyring)

    # Trailing bytes
    with pytest.raises(dc.FormatError):
        dc.decrypt_bytes(sealed + b"\x00", keyring)
    with pytest.raises(dc.FormatError):
        dc.decrypt_stream(io.BytesIO(sealed + b"\x00"), keyring)


def test_forged_sha256_fails_integrity():
    """Even if a holder of MK seals mismatched plain_sha256 in metadata, decrypt must reject it."""
    mk = dc.generate_master_key()
    keyring = {dc.compute_key_id(mk): mk}
    payload = b"hello world"
    wrong_sha = "0" * 64
    meta = {
        "cat": "output",
        "relpath": "bad_sha.txt",
        "plain_size": len(payload),
        "plain_sha256": wrong_sha,
        "mime": "text/plain",
    }
    hdr, w, m, t, chunk_key, _ = dc._seal_header_section(mk=mk, meta_dict=meta, thumb_webp=None)
    nonce, aad = dc._chunk_nonce_and_aad(hdr.raw_bytes, 0, is_final=True)
    b0 = AESGCM(chunk_key).encrypt(nonce, payload, aad)
    forged = hdr.raw_bytes + w + m + t + b0

    with pytest.raises(dc.IntegrityError):
        dc.decrypt_bytes(forged, keyring)


# ---------------------------------------------------------------------------
# 7. Strict JSON, Path Security, Symlinks & Collisions (§2.1, §3.3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_json",
    [
        b"\xef\xbb\xbf{}",
        b'{"a":1,"a":2}',
        b'{"nested":{"k":1,"k":2}}',
        b'{"x":NaN}',
        b'{"x":Infinity}',
        b'{"x":-Infinity}',
        b"[1,2,3]",
        b"not json",
    ],
)
def test_strict_json_rejections(bad_json: bytes):
    with pytest.raises(dc.FormatError):
        dc.parse_strict_json_object(bad_json)


@pytest.mark.parametrize(
    ("cat", "bad_path"),
    [
        ("output", ""),
        ("output", "/etc/passwd"),
        ("output", "a/"),
        ("output", "C:foo/bar.png"),
        ("output", "a\\b.png"),
        ("output", "a//b.png"),
        ("output", "./a.png"),
        ("output", "a/../b.png"),
        ("output", "a/./b.png"),
        ("output", "a\x00b.png"),
        ("output", "a\nb.png"),
        ("output", "_enc/secret.cgsenc"),
        ("output", "_enc"),
        ("archived", "_enc/a.cgsenc"),
        ("warmup", "_enc/a.cgsenc"),
        ("input", "_enc/a.cgsenc"),
        ("user", "_enc/a.cgsenc"),
        ("user", "_enc_workflows/a.cgsenc"),
        ("user", "default/workflows/my.json"),
        ("invalid_cat", "a.txt"),
    ],
)
def test_relpath_validation_rejections(cat: str, bad_path: str):
    with pytest.raises(dc.FormatError):
        dc.validate_relpath(cat, bad_path)


def test_workspace_classification_and_collisions(tmp_path: Path):
    assert dc.classify_workspace_path("output/2026/a.png") == ("output", "2026/a.png")
    assert dc.classify_workspace_path("user/default/workflows/main.json") == ("workflow", "main.json")
    assert dc.classify_workspace_path("user/default/comfy.templates.json") == (
        "user",
        "default/comfy.templates.json",
    )
    assert dc.classify_workspace_path("workflows-archived/old.json") == ("archived", "old.json")
    assert dc.classify_workspace_path("warmup/api.json") == ("warmup", "api.json")
    assert dc.classify_workspace_path("input/ref.png") == ("input", "ref.png")

    with pytest.raises(dc.FormatError):
        dc.classify_workspace_path("models/checkpoints/sdxl.safetensors")
    with pytest.raises(dc.FormatError):
        dc.classify_workspace_path("output/_enc/2026-12/foo.cgsenc")

    # Case & Unicode NFC/NFD collision keys match.
    nfc = unicodedata.normalize("NFC", "Café/Shot.PNG")
    nfd = unicodedata.normalize("NFD", "café/shot.png")
    assert nfc != nfd
    assert dc.canonical_collision_key(nfc) == dc.canonical_collision_key(nfd)

    # Symlink escape rejection.
    outside = tmp_path / "outside"
    outside.mkdir()
    root = tmp_path / "root"
    root.mkdir()
    (root / "link").symlink_to(outside)

    with pytest.raises(dc.FormatError):
        dc.safe_join_under_root(root, "link/escape.txt", cat="output")
    assert dc.safe_join_under_root(root, "safe/ok.txt", cat="output") == root / "safe" / "ok.txt"


def test_decrypt_file_refuses_symlink_and_overwrite(tmp_path: Path):
    mk = dc.generate_master_key()
    keyring = {dc.compute_key_id(mk): mk}
    enc = tmp_path / "item.cgsenc"
    enc.write_bytes(dc.encrypt_bytes(b"secret", mk=mk, cat="output", relpath="a.txt", mime="text/plain"))

    real_target = tmp_path / "real.txt"
    real_target.write_bytes(b"keep-me")
    link = tmp_path / "link.txt"
    link.symlink_to(real_target)

    with pytest.raises(dc.FormatError):
        dc.decrypt_file(enc, keyring, dst_path=link, allow_overwrite=True)
    assert real_target.read_bytes() == b"keep-me"

    with pytest.raises(FileExistsError):
        dc.decrypt_file(enc, keyring, dst_path=real_target, allow_overwrite=False)
    assert real_target.read_bytes() == b"keep-me"

    # Mid-stream chunk 1 authentication failure leaves neither destination nor temp files.
    two_chunks = dc.encrypt_bytes(
        b"A" * dc.CHUNK_SIZE + b"B" * 100,
        mk=mk,
        cat="output",
        relpath="two.bin",
        mime="application/octet-stream",
    )
    corrupted = bytearray(two_chunks)
    corrupted[-5] ^= 0xFF  # Corrupt tag of chunk 1 after chunk 0 succeeds
    bad_enc = tmp_path / "bad_chunk1.cgsenc"
    bad_enc.write_bytes(bytes(corrupted))
    out_dir = tmp_path / "atomic_out"
    out_dir.mkdir()
    target_atomic = out_dir / "two.bin"
    with pytest.raises(dc.AuthenticationError):
        dc.decrypt_file(bad_enc, keyring, dst_path=target_atomic)
    assert not target_atomic.exists()
    assert list(out_dir.iterdir()) == []


# ---------------------------------------------------------------------------
# 8. Key Backup File Format (§4.1) & Candidate Isolation (§2.3)
# ---------------------------------------------------------------------------


def test_key_file_format_and_validation():
    mk = bytes(range(32))
    raw = dc.format_key_file(mk)
    parsed_kid, parsed_mk = dc.parse_key_file(raw)
    assert parsed_kid == "2c72481f53d63ca878a8a8d0eba7916c"
    assert parsed_mk == mk

    # Reject wrong key_id
    bad_kid = json.loads(raw)
    bad_kid["key_id"] = "0" * 32
    with pytest.raises(dc.InvalidKeyError):
        dc.parse_key_file(json.dumps(bad_kid))

    # Reject padded base64url
    padded = json.loads(raw)
    padded["key"] = padded["key"] + "="
    with pytest.raises(dc.InvalidKeyError):
        dc.parse_key_file(json.dumps(padded))

    # Reject wrong format string
    bad_fmt = json.loads(raw)
    bad_fmt["format"] = "CGS-VAULT-KEY-2"
    with pytest.raises(dc.InvalidKeyError):
        dc.parse_key_file(json.dumps(bad_fmt))

    # Reject BOM
    with pytest.raises(dc.InvalidKeyError):
        dc.parse_key_file(b"\xef\xbb\xbf" + raw.encode("utf-8"))


def test_candidate_inspection_and_legacy_x25519_isolation():
    mk = dc.generate_master_key()
    sealed = dc.encrypt_bytes(b"hi", mk=mk, cat="output", relpath="a.txt", mime="text/plain")
    props = dc.build_drive_app_properties("output", dc.compute_key_id(mk))
    assert set(props.keys()) == dc.ALLOWED_APP_PROPERTIES
    assert props["cgs_enc"] == "1"

    # Normal plaintext
    plain_insp = dc.inspect_drive_candidate(
        name="photo.png", parent_relpath="output", app_properties={}, prefix_bytes=b"\x89PNG\r\n\x1a\n"
    )
    assert plain_insp.status == "plaintext"
    assert plain_insp.is_encrypted_candidate is False

    # Normal v1 candidate
    v1_insp = dc.inspect_drive_candidate(
        name=dc.generate_encrypted_filename(),
        parent_relpath="output/_enc/2026-12",
        app_properties=props,
        prefix_bytes=sealed[:128],
    )
    assert v1_insp.status == "v1_candidate"
    assert v1_insp.header is not None

    # Detected purely by magic even if properties & extension are lost (§2.3)
    magic_only = dc.inspect_drive_candidate(
        name="renamed.bin", parent_relpath="output", app_properties={}, prefix_bytes=sealed[:128]
    )
    assert magic_only.status == "v1_candidate"

    # Legacy X25519 experimental file isolated (never treated as plaintext or v1)
    legacy_bytes = json.dumps({"scheme": "x25519-aes256gcm-v1", "ephemeral_public_key": "..."}).encode()
    legacy_insp = dc.inspect_drive_candidate(
        name="old.enc", parent_relpath="output", app_properties={}, prefix_bytes=legacy_bytes
    )
    assert legacy_insp.status == "legacy_x25519"
    assert legacy_insp.is_encrypted_candidate is True

    # Unknown version isolated
    v2 = bytearray(sealed)
    struct.pack_into(">H", v2, 6, 9)
    v2_insp = dc.inspect_drive_candidate(
        name="future.cgsenc", parent_relpath="output/_enc/2026-12", app_properties=props, prefix_bytes=bytes(v2)
    )
    assert v2_insp.status == "unsupported_version"

    # Property conflict (cgs_kid mismatches header)
    bad_props = {**props, "cgs_kid": "f" * 32}
    conflict_insp = dc.inspect_drive_candidate(
        name="x.cgsenc", parent_relpath="output/_enc/2026-12", app_properties=bad_props, prefix_bytes=sealed[:128]
    )
    assert conflict_insp.status == "property_conflict"

    # Corrupt candidate in managed directory
    corrupt_insp = dc.inspect_drive_candidate(
        name="broken.cgsenc", parent_relpath="output/_enc/2026-12", app_properties=props, prefix_bytes=b"garbage"
    )
    assert corrupt_insp.status == "corrupt"

    # Authenticated appProperties verification: matching & missing pass, conflicts fail.
    opened, _ = dc.decrypt_bytes(sealed, {dc.compute_key_id(mk): mk})
    dc.verify_app_properties(opened, props)
    dc.verify_app_properties(opened, {})
    with pytest.raises(dc.FormatError):
        dc.verify_app_properties(opened, {**props, "cgs_cat": "workflow"})
    with pytest.raises(dc.FormatError):
        dc.verify_app_properties(opened, {**props, "cgs_kid": "0" * 32})
    with pytest.raises(dc.FormatError):
        dc.verify_app_properties(opened, {**props, "cgs_enc": "0"})


def test_drive_crypto_has_zero_framework_dependencies():
    """Importing drive_crypto directly must not pull in FastAPI or SQLAlchemy."""
    code = (
        "import sys; sys.path.insert(0, 'api/app/gpu'); "
        "import drive_crypto; "
        "assert 'fastapi' not in sys.modules; "
        "assert 'sqlalchemy' not in sys.modules; "
        "assert 'PIL' not in sys.modules; "
        "print('ok')"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert res.stdout.strip() == "ok"
