from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from lut_match.io import (
    _decode_adobe_z85,
    _encode_adobe_z85,
    apply_lut,
    identity_lut,
    inspect_lut,
    load_cube,
    load_hald_clut,
    load_xmp_profile,
    parse_xmp_profile,
    save_cube,
    save_hald_clut,
    save_xmp_profile,
    serialize_xmp_profile,
)


def test_cube_roundtrip_and_r_fastest_order(tmp_path: Path):
    # Asymmetric non-identity LUT to catch any axis-transposition bug
    lut = identity_lut(17).copy()
    lut[16, 0, 0] = [0.91, 0.12, 0.03]  # pure R=1, G=0, B=0 -> should be index 16 in .cube
    lut[0, 16, 0] = [0.04, 0.88, 0.11]  # R=0, G=1, B=0 -> index 16*17
    lut[0, 0, 16] = [0.05, 0.15, 0.94]  # R=0, G=0, B=1 -> index 16*17*17

    cube_path = tmp_path / "test_order.cube"
    save_cube(lut, cube_path, title="OrderCheck")

    data_lines = [
        ln.strip()
        for ln in cube_path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.startswith(("TITLE", "LUT_3D_SIZE", "DOMAIN_", "#"))
    ]
    assert len(data_lines) == 17 ** 3
    assert [float(x) for x in data_lines[16].split()] == [0.91, 0.12, 0.03]
    assert [float(x) for x in data_lines[16 * 17].split()] == [0.04, 0.88, 0.11]
    assert [float(x) for x in data_lines[16 * 17 * 17].split()] == [0.05, 0.15, 0.94]

    loaded, meta = load_cube(cube_path)
    assert meta["title"] == "OrderCheck"
    assert meta["size"] == 17
    assert np.allclose(loaded, lut, atol=1e-6)


def test_hald_clut_roundtrip(tmp_path: Path):
    ident = identity_lut(33)
    # Smooth nonlinear color grade
    lut = np.clip(0.85 * ident + 0.05, 0.0, 1.0)
    hald_path = tmp_path / "hald.png"
    save_hald_clut(lut, hald_path, level=8)
    loaded = load_hald_clut(hald_path, target_size=33)
    assert loaded.shape == (33, 33, 33, 3)
    assert np.max(np.abs(loaded - lut)) < 1.0 / 255.0 + 1e-3


def test_tetrahedral_interpolation_exactness():
    ident = identity_lut(17)
    rng = np.random.default_rng(123)
    pts = rng.uniform(0.0, 1.0, size=(500, 3))
    out_ident = apply_lut(pts, ident)
    assert np.allclose(out_ident, pts, atol=1e-12)

    # Exact recovery on lattice nodes for an arbitrary non-linear LUT
    custom = np.clip(ident ** 1.3 * 0.9 + 0.03, 0.0, 1.0)
    out_nodes = apply_lut(ident, custom)
    assert np.allclose(out_nodes, custom, atol=1e-12)


def test_inspect_lut_detects_inversions_and_roughness():
    ident = identity_lut(17)
    m_id = inspect_lut(ident)
    assert m_id["inversion_count"] == 0
    assert m_id["inversion_rate"] == 0.0
    assert m_id["laplacian_roughness"] < 1e-12
    assert m_id["skin_hue_shift_deg"] == 0.0

    broken = ident.copy()
    broken[5:8, 5, 5, 0] = [0.9, 0.2, 0.1]
    m_br = inspect_lut(broken)
    assert m_br["inversion_count"] > 0
    assert m_br["inversion_rate"] > 0.0
    assert m_br["laplacian_roughness"] > 0.01


def test_save_cube_sanitizes_title(tmp_path: Path):
    ident = identity_lut(17)
    cube_path = tmp_path / "sanitized.cube"
    save_cube(ident, cube_path, title='Bad "Title"\r\nInjected')
    lines = cube_path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == 'TITLE "Bad  Title   Injected"'
    assert lines[1] == "LUT_3D_SIZE 17"


def test_adobe_z85_roundtrip_all_tail_lengths():
    for length in (0, 1, 2, 3, 4, 5, 6, 7, 8, 17, 64, 255):
        raw = bytes((i * 37 + 13) & 0xFF for i in range(length))
        enc = _encode_adobe_z85(raw)
        assert '"' not in enc and "<" not in enc and ">" not in enc and "&" not in enc
        assert _decode_adobe_z85(enc) == raw


def test_xmp_creative_profile_roundtrip_xml_and_integrity(tmp_path: Path):
    ident = identity_lut(33)
    lut = np.clip(0.88 * np.power(ident, 1.08) * np.array([1.05, 0.99, 0.92]) + 0.03, 0.0, 1.0)
    xmp_path = tmp_path / "film_look.xmp"
    special_title = 'Teal & Orange <"Cinema"> \'2383\''
    save_xmp_profile(lut, xmp_path, title=special_title, group="Studio & Lab")

    xml_text = xmp_path.read_text(encoding="utf-8")
    # Must parse as strictly well-formed XML
    root = ET.fromstring(xml_text)
    assert root.tag.endswith("xmpmeta")

    loaded, meta = load_xmp_profile(xmp_path)
    assert meta["divisions"] == 32
    assert meta["title"] == special_title
    assert meta["group"] == "Studio & Lab"
    assert len(meta["table_id"]) == 32
    assert loaded.shape == (32, 32, 32, 3)

    expected32 = apply_lut(identity_lut(32), lut)
    assert float(np.max(np.abs(loaded - expected32))) <= 1.0 / 65535.0 + 1e-7

    # Tampering with table fingerprint must fail MD5 verification
    bad_xml = xml_text.replace(f'crs:RGBTable="{meta["table_id"]}"', 'crs:RGBTable="' + "0" * 32 + '"')
    with pytest.raises(ValueError):
        parse_xmp_profile(bad_xml)


def test_xmp_security_hardening_and_xml_interop():
    import hashlib
    import struct
    import zlib
    from lut_match.io import _decode_adobe_z85, _encode_adobe_z85, serialize_xmp_profile

    # 1) Non-canonical Z85 tail chunk rejected
    with pytest.raises(ValueError):
        _decode_adobe_z85("##")

    # 2) XML 1.0 illegal control characters stripped cleanly so XML stays valid
    ident = identity_lut(17)
    xmp_ctrl = serialize_xmp_profile(ident, title="Clean\x00\x07Look", group="Lab\x1fA")
    root = ET.fromstring(xmp_ctrl)
    assert root.tag.endswith("xmpmeta")
    _, meta_ctrl = parse_xmp_profile(xmp_ctrl)
    assert meta_ctrl["title"] == "CleanLook"
    assert meta_ctrl["group"] == "LabA"

    # 3) Single-quoted XML attributes, whitespace around '=', and numeric char refs supported
    xmp_sq = (
        xmp_ctrl.replace('crs:RGBTable="', "crs:RGBTable = '")
        .replace(f'"{meta_ctrl["table_id"]}"', f"'{meta_ctrl['table_id']}'")
        .replace("CleanLook", "Clean &#38; &#x50;ro")
    )
    # Fix closing quote on crs:RGBTable
    xmp_sq = xmp_sq.replace(f"crs:RGBTable = '{meta_ctrl['table_id']}\"", f"crs:RGBTable = '{meta_ctrl['table_id']}'")
    _, meta_sq = parse_xmp_profile(xmp_sq)
    assert meta_sq["title"] == "Clean & Pro"

    # 4) Zip bomb / oversized declared expected_size rejected without huge allocation
    bomb_payload = struct.pack("<I", 0xFFFFFFFF) + zlib.compress(b"\x00" * 1024)
    bomb_id = "A" * 32
    bomb_xml = f'<x crs:RGBTable="{bomb_id}" crs:Table_{bomb_id}="{_encode_adobe_z85(bomb_payload)}" />'
    with pytest.raises(ValueError, match="out of bounds"):
        parse_xmp_profile(bomb_xml)

    # Actual compressed payload exceeding MAX_RAW_BYTES even with small declared size
    over_raw = b"\x00" * 300_000
    over_payload = struct.pack("<I", 196_652) + zlib.compress(over_raw)
    over_xml = f'<x crs:RGBTable="{bomb_id}" crs:Table_{bomb_id}="{_encode_adobe_z85(over_payload)}" />'
    with pytest.raises(ValueError, match="exceeds maximum"):
        parse_xmp_profile(over_xml)

    # 5) Non-sRGB DNG footer (e.g. ProPhoto primaries=2, linear gamma=0) rejected explicitly
    div = 2
    header = struct.pack("<4I", 1, 1, 3, div)
    deltas = b"\x00" * (div ** 3 * 3 * 2)
    footer_prophoto = struct.pack("<3I2d", 2, 0, 0, 0.0, 2.0)
    raw_pp = header + deltas + footer_prophoto
    tid_pp = hashlib.md5(raw_pp).hexdigest().upper()
    enc_pp = _encode_adobe_z85(struct.pack("<I", len(raw_pp)) + zlib.compress(raw_pp))
    xml_pp = f'<x crs:RGBTable="{tid_pp}" crs:Table_{tid_pp}="{enc_pp}" />'
    with pytest.raises(ValueError, match="color space"):
        parse_xmp_profile(xml_pp)

    # 6) Trailing bytes inside raw RGBTable buffer rejected
    footer_srgb = struct.pack("<3I2d", 0, 1, 0, 0.0, 2.0)
    raw_extra = header + deltas + footer_srgb + b"\x01\x02\x03\x04"
    tid_ex = hashlib.md5(raw_extra).hexdigest().upper()
    enc_ex = _encode_adobe_z85(struct.pack("<I", len(raw_extra)) + zlib.compress(raw_extra))
    xml_ex = f'<x crs:RGBTable="{tid_ex}" crs:Table_{tid_ex}="{enc_ex}" />'
    with pytest.raises(ValueError, match="length mismatch"):
        parse_xmp_profile(xml_ex)
