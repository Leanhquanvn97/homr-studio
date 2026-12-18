from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from app.main import (
    app,
    find_homr_output_xml,
    normalize_image_to_png,
    parse_pdf_page_selection,
    sanitize_slug,
)


def _make_png_bytes(width: int = 120, height: int = 80) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(255, 255, 255)).save(buf, format="PNG")
    return buf.getvalue()


def test_sanitize_slug() -> None:
    assert sanitize_slug("Beo Dat May Troi!") == "Beo_Dat_May_Troi"
    assert sanitize_slug("   ") == "homr_score"


def test_health_and_web_ui_endpoints() -> None:
    client = TestClient(app)

    ui = client.get("/")
    assert ui.status_code == 200
    assert "HOMR Studio" in ui.text

    health = client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["engine"] == "homr"
    assert "cuda_available" in body
    assert "token_required" in body


def test_token_protection_enforced_when_configured(monkeypatch) -> None:
    monkeypatch.setenv("OMR_SHARED_TOKEN", "top-secret-pin")
    client = TestClient(app)

    res = client.post(
        "/convert",
        files=[("files", ("page1.png", _make_png_bytes(), "image/png"))],
    )
    assert res.status_code == 401

    bad = client.post(
        "/convert",
        headers={"X-OMR-Token": "wrong"},
        files=[("files", ("page1.png", _make_png_bytes(), "image/png"))],
    )
    assert bad.status_code == 401


def test_normalize_image_downscales_oversized_photos(tmp_path: Path) -> None:
    out = tmp_path / "out.png"
    raw = _make_png_bytes(width=400, height=200)
    normalize_image_to_png(raw, out, max_dim=200)
    with Image.open(out) as img:
        assert max(img.size) == 200


def test_find_homr_output_xml_prefers_merged_output(tmp_path: Path) -> None:
    single = tmp_path / "page_001.musicxml"
    merged = tmp_path / "merged_page_001.musicxml"
    single.write_text("<score-partwise/>", encoding="utf-8")
    merged.write_text("<score-partwise><work/></score-partwise>", encoding="utf-8")

    found = find_homr_output_xml(tmp_path, [tmp_path / "page_001.png"])
    assert found == merged


def test_convert_endpoint_invokes_homr_with_ordered_pages(monkeypatch) -> None:
    monkeypatch.delenv("OMR_SHARED_TOKEN", raising=False)
    sample_xml = '<?xml version="1.0"?><score-partwise version="4.0"></score-partwise>'
    captured_cmds: list[list[str]] = []

    def fake_run(cmd, cwd, capture_output, text, timeout):
        captured_cmds.append(cmd)
        out_xml = Path(cwd) / "merged_page_001.musicxml"
        out_xml.write_text(sample_xml, encoding="utf-8")

        class _Proc:
            returncode = 0
            stdout = "ok"
            stderr = ""

        return _Proc()

    client = TestClient(app)
    with patch("app.main.shutil.which", return_value="/usr/local/bin/homr"), patch(
        "app.main.subprocess.run", side_effect=fake_run
    ):
        res = client.post(
            "/convert",
            data={"title": "Two Page Song"},
            files=[
                ("files", ("p1.png", _make_png_bytes(), "image/png")),
                ("files", ("p2.png", _make_png_bytes(), "image/png")),
            ],
        )

    assert res.status_code == 200, res.text
    body = res.json()
    assert body["page_count"] == 2
    assert body["filename"] == "Two_Page_Song.musicxml"
    assert body["musicxml"] == sample_xml
    assert len(captured_cmds) == 1
    assert len(captured_cmds[0]) == 3  # homr + 2 normalized page PNGs


def test_parse_pdf_page_selection_supports_ranges_and_order() -> None:
    assert parse_pdf_page_selection("20-22, 25", 100) == [20, 21, 22, 25]
    assert parse_pdf_page_selection("14, 15", 50) == [14, 15]
    assert parse_pdf_page_selection(None, 3) == [1, 2, 3]


def test_pdf_session_open_thumbs_and_selected_pages_convert(monkeypatch) -> None:
    monkeypatch.delenv("OMR_SHARED_TOKEN", raising=False)
    sample_xml = '<?xml version="1.0"?><score-partwise version="4.0"></score-partwise>'

    # Minimal valid 2-page PDF via pypdfium2 (or stub if pypdfium2 not installed in lightweight CI)
    try:
        import pypdfium2 as pdfium  # type: ignore[import-not-found]
    except Exception:
        return

    doc = pdfium.PdfDocument.new()
    doc.new_page(200, 260)
    doc.new_page(200, 260)
    doc.new_page(200, 260)
    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    pdf_bytes = buf.getvalue()

    captured_cmds: list[list[str]] = []

    def fake_run(cmd, cwd, capture_output, text, timeout):
        captured_cmds.append(cmd)
        (Path(cwd) / "merged_page_001.musicxml").write_text(sample_xml, encoding="utf-8")

        class _Proc:
            returncode = 0
            stdout = "ok"
            stderr = ""

        return _Proc()

    client = TestClient(app)
    open_res = client.post(
        "/pdf/open",
        files={"file": ("PianoBook.pdf", pdf_bytes, "application/pdf")},
    )
    assert open_res.status_code == 200, open_res.text
    sess = open_res.json()
    assert sess["page_count"] == 3
    sid = sess["session_id"]

    thumbs_res = client.post(
        f"/pdf/{sid}/thumbs",
        json={"start_page": 1, "count": 2, "thumb_width": 160},
    )
    assert thumbs_res.status_code == 200, thumbs_res.text
    thumbs = thumbs_res.json()
    assert len(thumbs["pages"]) == 2
    assert thumbs["pages"][0]["data_url"].startswith("data:image/jpeg;base64,")

    render_res = client.post(
        f"/pdf/{sid}/render-page",
        json={"page": 2, "width": 800, "quality": 82},
    )
    assert render_res.status_code == 200, render_res.text
    rendered = render_res.json()
    assert rendered["page"] == 2
    assert rendered["filename"] == "PianoBook_p2.jpg"
    assert rendered["width"] >= 400
    assert rendered["data_url"].startswith("data:image/jpeg;base64,")

    with patch("app.main.shutil.which", return_value="/usr/local/bin/homr"), patch(
        "app.main.subprocess.run", side_effect=fake_run
    ):
        conv_res = client.post(
            f"/pdf/{sid}/convert",
            json={"pages": [2, 3], "title": "Book Song"},
        )
    assert conv_res.status_code == 200, conv_res.text
    body = conv_res.json()
    assert body["page_count"] == 2
    assert body["filename"] == "Book_Song.musicxml"
    assert len(captured_cmds[0]) == 3

    close_res = client.delete(f"/pdf/{sid}")
    assert close_res.status_code == 200
