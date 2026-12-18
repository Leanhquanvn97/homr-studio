from __future__ import annotations

import base64
import io
import os
import re
import secrets
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

MAX_FILES = int(os.environ.get("HOMR_MAX_FILES", "30"))
MAX_TOTAL_PAGES = int(os.environ.get("HOMR_MAX_TOTAL_PAGES", "40"))
MAX_FILE_BYTES = int(os.environ.get("HOMR_MAX_FILE_MB", "150")) * 1024 * 1024
PDF_SESSION_TTL_SEC = int(os.environ.get("HOMR_PDF_SESSION_TTL_SEC", "1800"))
MAX_PDF_SESSIONS = int(os.environ.get("HOMR_MAX_PDF_SESSIONS", "6"))
ALLOWED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
ALLOWED_PDF_EXTS = {".pdf"}

HOMR_TIMEOUT_PER_PAGE_SEC = int(os.environ.get("HOMR_TIMEOUT_PER_PAGE_SEC", "180"))
STATIC_INDEX_PATH = Path(__file__).resolve().parent / "static" / "index.html"


@dataclass
class PdfSession:
    session_id: str
    filename: str
    pdf_path: Path
    workdir: Path
    page_count: int
    created_at: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)


_PDF_SESSIONS: dict[str, PdfSession] = {}
_PDF_LOCK = threading.Lock()


class PdfThumbBatchRequest(BaseModel):
    start_page: int = Field(1, ge=1)
    count: int = Field(12, ge=1, le=24)
    thumb_width: int = Field(240, ge=120, le=480)


class PdfConvertPagesRequest(BaseModel):
    pages: list[int] = Field(..., min_length=1, max_length=40)
    title: str | None = None


class PdfRenderPageRequest(BaseModel):
    page: int = Field(..., ge=1)
    width: int = Field(1400, ge=400, le=2400)
    quality: int = Field(84, ge=60, le=95)


def _parse_cors_origins() -> list[str]:
    raw = os.environ.get("CORS_ORIGINS", "*").strip()
    if not raw or raw == "*":
        return ["*"]
    return [o.strip() for o in raw.split(",") if o.strip()]


app = FastAPI(
    title="HOMR Studio — Multi-Page Sheet Music OMR Server",
    version="0.2.0",
    description=(
        "Self-hosted GPU/CPU multi-page Optical Music Recognition (OMR) Web UI & REST API "
        "powered by liebharc/homr. Converts ordered sheet photos and selected book PDF pages into MusicXML."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_parse_cors_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


def get_configured_token() -> str:
    return os.environ.get("OMR_SHARED_TOKEN", "").strip()


def _verify_token(token_header: str | None) -> None:
    expected = get_configured_token()
    if not expected:
        return
    if not token_header or not secrets.compare_digest(token_header.strip(), expected):
        raise HTTPException(status_code=401, detail="Invalid or missing X-OMR-Token header.")


def _detect_onnx_providers() -> tuple[list[str], bool]:
    try:
        import onnxruntime as ort  # type: ignore[import-not-found]

        providers = list(ort.get_available_providers())
        cuda_ok = "CUDAExecutionProvider" in providers
        return providers, cuda_ok
    except Exception:
        return [], False


def sanitize_slug(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", text.strip()).strip("_")
    return cleaned[:64] or "homr_score"


def _cleanup_expired_pdf_sessions() -> None:
    now = time.time()
    expired_ids: list[str] = []
    with _PDF_LOCK:
        for sid, sess in _PDF_SESSIONS.items():
            if now - sess.last_accessed > PDF_SESSION_TTL_SEC:
                expired_ids.append(sid)
        for sid in expired_ids:
            sess = _PDF_SESSIONS.pop(sid, None)
            if sess:
                shutil.rmtree(sess.workdir, ignore_errors=True)
        # Enforce max concurrent PDF sessions (evict least-recently used)
        while len(_PDF_SESSIONS) > MAX_PDF_SESSIONS:
            oldest_id = min(_PDF_SESSIONS, key=lambda k: _PDF_SESSIONS[k].last_accessed)
            sess = _PDF_SESSIONS.pop(oldest_id, None)
            if sess:
                shutil.rmtree(sess.workdir, ignore_errors=True)


def _get_pdf_session(session_id: str) -> PdfSession:
    _cleanup_expired_pdf_sessions()
    with _PDF_LOCK:
        sess = _PDF_SESSIONS.get(session_id)
        if not sess or not sess.pdf_path.exists():
            raise HTTPException(
                status_code=404,
                detail="PDF session expired or not found. Please open the book PDF again.",
            )
        sess.last_accessed = time.time()
        return sess


def _require_pdfium():
    try:
        import pypdfium2 as pdfium  # type: ignore[import-not-found]

        return pdfium
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"PDF support requires pypdfium2 in this environment: {exc}",
        ) from exc


def parse_pdf_page_selection(spec: str | None, total_pages: int) -> list[int]:
    """Parses optional page selector strings like '20,21' or '14-16,18' into ordered 1-based pages."""
    if not spec or not spec.strip():
        return list(range(1, total_pages + 1))

    selected: list[int] = []
    for part in spec.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            bounds = token.split("-", 1)
            try:
                start = int(bounds[0].strip())
                end = int(bounds[1].strip())
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=f"Invalid page range '{token}'.") from exc
            step = 1 if end >= start else -1
            for p in range(start, end + step, step):
                if 1 <= p <= total_pages:
                    selected.append(p)
        else:
            try:
                p = int(token)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=f"Invalid page number '{token}'.") from exc
            if 1 <= p <= total_pages:
                selected.append(p)

    if not selected:
        raise HTTPException(
            status_code=400,
            detail=f"No valid pages in selection '{spec}' (PDF has {total_pages} page(s)).",
        )
    if len(selected) > MAX_TOTAL_PAGES:
        raise HTTPException(
            status_code=400,
            detail=f"Selected {len(selected)} pages exceeds limit of {MAX_TOTAL_PAGES} pages per score.",
        )
    return selected


def _rasterize_pdf_pages_to_pngs(
    pdf_source: bytes | Path,
    workdir: Path,
    start_index: int,
    selected_pages: list[int] | None = None,
) -> list[Path]:
    """Renders requested 1-based pages (or all pages) of a PDF to 260 DPI RGB PNG images for HOMR."""
    pdfium = _require_pdfium()
    pages: list[Path] = []
    doc = pdfium.PdfDocument(str(pdf_source) if isinstance(pdf_source, Path) else pdf_source)
    try:
        total = len(doc)
        indices = (
            [p - 1 for p in selected_pages if 1 <= p <= total]
            if selected_pages is not None
            else list(range(total))
        )
        scale = 260.0 / 72.0
        for idx in indices:
            if start_index + len(pages) > MAX_TOTAL_PAGES:
                raise HTTPException(
                    status_code=400,
                    detail=f"Too many total pages (max {MAX_TOTAL_PAGES} pages per score).",
                )
            page = doc[idx]
            try:
                bitmap = page.render(scale=scale)
                pil_img = bitmap.to_pil().convert("RGB")
                out_path = workdir / f"page_{start_index + len(pages):03d}.png"
                pil_img.save(out_path, format="PNG")
                pages.append(out_path)
            finally:
                page.close()
    finally:
        doc.close()
    return pages


def _render_pdf_thumbnails_batch(
    sess: PdfSession,
    page_nums: list[int],
    thumb_width: int,
) -> list[dict[str, Any]]:
    """Renders and caches JPEG thumbnail data URLs, opening the PDF at most once per batch."""
    results: dict[int, str] = {}
    missing: list[int] = []

    for page_num in page_nums:
        cache_file = sess.workdir / f"thumb_p{page_num}_w{thumb_width}.jpg"
        if cache_file.exists():
            b64 = base64.b64encode(cache_file.read_bytes()).decode("ascii")
            results[page_num] = f"data:image/jpeg;base64,{b64}"
        else:
            missing.append(page_num)

    if missing:
        pdfium = _require_pdfium()
        doc = pdfium.PdfDocument(str(sess.pdf_path))
        try:
            total = len(doc)
            for page_num in missing:
                if page_num < 1 or page_num > total:
                    raise HTTPException(status_code=400, detail=f"Page {page_num} is out of bounds.")
                page = doc[page_num - 1]
                try:
                    page_w_pt = max(1.0, float(page.get_width()))
                    scale = max(0.2, min(2.0, thumb_width / page_w_pt))
                    bitmap = page.render(scale=scale)
                    pil_img = bitmap.to_pil().convert("RGB")
                    buf = io.BytesIO()
                    pil_img.save(buf, format="JPEG", quality=74, optimize=True)
                    jpg_bytes = buf.getvalue()
                    cache_file = sess.workdir / f"thumb_p{page_num}_w{thumb_width}.jpg"
                    cache_file.write_bytes(jpg_bytes)
                    b64 = base64.b64encode(jpg_bytes).decode("ascii")
                    results[page_num] = f"data:image/jpeg;base64,{b64}"
                finally:
                    page.close()
        finally:
            doc.close()

    return [{"page": p, "data_url": results[p]} for p in page_nums]


def normalize_image_to_png(img_bytes: bytes, dest_path: Path, max_dim: int = 3400) -> Path:
    """Applies EXIF rotation (critical for phone camera photos) and saves clean RGB PNG."""
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp.write(img_bytes)
        tmp_path = Path(tmp.name)
    try:
        with Image.open(tmp_path) as img:
            oriented = ImageOps.exif_transpose(img).convert("RGB")
            if max(oriented.size) > max_dim:
                oriented.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
            oriented.save(dest_path, format="PNG")
    finally:
        tmp_path.unlink(missing_ok=True)
    return dest_path


def find_homr_output_xml(workdir: Path, page_paths: list[Path]) -> Path | None:
    """Locates HOMR's output .musicxml (merged_*.musicxml for multi-page or <stem>.musicxml for single)."""
    candidates = sorted(
        workdir.glob("*.musicxml"),
        key=lambda p: (0 if p.name.startswith("merged_") else 1, -p.stat().st_mtime),
    )
    if candidates:
        return candidates[0]
    xml_candidates = sorted(
        workdir.glob("*.xml"),
        key=lambda p: (0 if p.name.startswith("merged_") else 1, -p.stat().st_mtime),
    )
    if xml_candidates:
        return xml_candidates[0]
    if page_paths:
        expected = page_paths[0].with_suffix(".musicxml")
        if expected.exists():
            return expected
    return None


def _execute_homr_on_pages(
    workdir: Path,
    page_paths: list[Path],
    title: str | None,
    fallback_stem: str,
    started: float,
) -> dict[str, Any]:
    homr_bin = shutil.which("homr")
    if not homr_bin:
        raise HTTPException(status_code=500, detail="homr CLI is not installed in this environment.")

    if not page_paths:
        raise HTTPException(status_code=400, detail="No valid sheet music pages were found.")

    providers, cuda_ok = _detect_onnx_providers()
    cmd = [homr_bin, *[str(p) for p in page_paths]]
    timeout_sec = max(120, len(page_paths) * HOMR_TIMEOUT_PER_PAGE_SEC)

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(workdir),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(
            status_code=504,
            detail=f"HOMR timed out after {timeout_sec}s processing {len(page_paths)} page(s).",
        ) from exc

    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "Unknown HOMR error").strip()[-800:]
        raise HTTPException(
            status_code=500,
            detail=f"HOMR exited with code {proc.returncode}: {err_tail}",
        )

    xml_path = find_homr_output_xml(workdir, page_paths)
    if not xml_path or not xml_path.exists():
        out_tail = (proc.stdout or proc.stderr or "").strip()[-400:]
        raise HTTPException(
            status_code=500,
            detail=f"HOMR finished without producing a .musicxml file. Output: {out_tail}",
        )

    musicxml_text = xml_path.read_text(encoding="utf-8", errors="replace")
    elapsed_sec = round(time.perf_counter() - started, 2)
    output_stem = sanitize_slug(title or fallback_stem)

    return {
        "musicxml": musicxml_text,
        "filename": f"{output_stem}.musicxml",
        "title": (title or fallback_stem.replace("_", " ").replace("-", " ").title()).strip(),
        "page_count": len(page_paths),
        "elapsed_sec": elapsed_sec,
        "cuda_used": cuda_ok,
        "providers": providers,
        "warnings": [],
    }


async def _run_homr_conversion(
    files: list[UploadFile],
    title: str | None,
    pdf_pages: str | None = None,
) -> dict[str, Any]:
    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one sheet music photo or PDF.")
    if len(files) > MAX_FILES:
        raise HTTPException(status_code=400, detail=f"Too many files (max {MAX_FILES}).")

    started = time.perf_counter()
    workdir = Path(tempfile.mkdtemp(prefix="homr_studio_"))

    try:
        page_paths: list[Path] = []
        first_stem = "homr_score"

        for idx, upload in enumerate(files):
            raw_name = upload.filename or f"page_{idx + 1}.png"
            suffix = Path(raw_name).suffix.lower()
            if idx == 0:
                first_stem = Path(raw_name).stem or "homr_score"

            if suffix not in ALLOWED_IMAGE_EXTS and suffix not in ALLOWED_PDF_EXTS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported file '{raw_name}'. Upload PNG, JPG, WEBP, or PDF sheet music.",
                )

            data = await upload.read()
            if not data:
                raise HTTPException(status_code=400, detail=f"File '{raw_name}' is empty.")
            if len(data) > MAX_FILE_BYTES:
                raise HTTPException(
                    status_code=400,
                    detail=f"File '{raw_name}' exceeds {MAX_FILE_BYTES // (1024 * 1024)} MB limit.",
                )

            if suffix in ALLOWED_PDF_EXTS:
                selected_list: list[int] | None = None
                if pdf_pages and pdf_pages.strip():
                    pdfium = _require_pdfium()
                    doc = pdfium.PdfDocument(data)
                    try:
                        total_doc_pages = len(doc)
                    finally:
                        doc.close()
                    selected_list = parse_pdf_page_selection(pdf_pages, total_doc_pages)
                rendered = _rasterize_pdf_pages_to_pngs(
                    data, workdir, start_index=len(page_paths) + 1, selected_pages=selected_list
                )
                page_paths.extend(rendered)
            else:
                if len(page_paths) + 1 > MAX_TOTAL_PAGES:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Too many total pages (max {MAX_TOTAL_PAGES} pages per score).",
                    )
                dest = workdir / f"page_{len(page_paths) + 1:03d}.png"
                try:
                    normalize_image_to_png(data, dest)
                except Exception as exc:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Could not decode image '{raw_name}': {exc}",
                    ) from exc
                page_paths.append(dest)

        return _execute_homr_on_pages(workdir, page_paths, title, first_stem, started)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def serve_web_ui() -> HTMLResponse:
    if STATIC_INDEX_PATH.exists():
        return HTMLResponse(STATIC_INDEX_PATH.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>HOMR Studio API</h1><p>Visit <a href='/docs'>/docs</a>.</p>")


@app.get("/health")
def health() -> dict[str, Any]:
    providers, cuda_ok = _detect_onnx_providers()
    homr_bin = shutil.which("homr")
    return {
        "status": "ok" if homr_bin else "degraded",
        "engine": "homr",
        "homr_available": bool(homr_bin),
        "cuda_available": cuda_ok,
        "providers": providers,
        "token_required": bool(get_configured_token()),
        "pdf_page_selector": True,
    }


@app.post("/pdf/open")
async def open_pdf_session(
    file: UploadFile = File(...),
    x_omr_token: str | None = Header(default=None, alias="X-OMR-Token"),
) -> dict[str, Any]:
    """Uploads a piano book PDF once so users can visually browse thumbnails and select sheet pages."""
    _verify_token(x_omr_token)
    _cleanup_expired_pdf_sessions()

    raw_name = file.filename or "book.pdf"
    if Path(raw_name).suffix.lower() != ".pdf":
        raise HTTPException(status_code=400, detail="Please upload a .pdf piano book or score.")

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded PDF is empty.")
    if len(data) > MAX_FILE_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"PDF exceeds {MAX_FILE_BYTES // (1024 * 1024)} MB limit.",
        )

    pdfium = _require_pdfium()
    workdir = Path(tempfile.mkdtemp(prefix="homr_pdf_sess_"))
    pdf_path = workdir / "source.pdf"
    pdf_path.write_bytes(data)

    try:
        doc = pdfium.PdfDocument(str(pdf_path))
        try:
            page_count = len(doc)
        finally:
            doc.close()
    except Exception as exc:
        shutil.rmtree(workdir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=f"Could not read PDF: {exc}") from exc

    if page_count <= 0:
        shutil.rmtree(workdir, ignore_errors=True)
        raise HTTPException(status_code=400, detail="PDF contains zero pages.")

    session_id = uuid.uuid4().hex[:14]
    sess = PdfSession(
        session_id=session_id,
        filename=raw_name,
        pdf_path=pdf_path,
        workdir=workdir,
        page_count=page_count,
    )
    with _PDF_LOCK:
        _PDF_SESSIONS[session_id] = sess
    _cleanup_expired_pdf_sessions()

    return {
        "session_id": session_id,
        "filename": raw_name,
        "page_count": page_count,
    }


@app.post("/pdf/{session_id}/thumbs")
def get_pdf_thumbnails(
    session_id: str,
    payload: PdfThumbBatchRequest,
    x_omr_token: str | None = Header(default=None, alias="X-OMR-Token"),
) -> dict[str, Any]:
    """Returns fast JPEG thumbnail data URLs for a slice of pages in an open book PDF."""
    _verify_token(x_omr_token)
    sess = _get_pdf_session(session_id)

    start = max(1, min(sess.page_count, payload.start_page))
    end = min(sess.page_count, start + payload.count - 1)
    items = _render_pdf_thumbnails_batch(sess, list(range(start, end + 1)), payload.thumb_width)
    return {
        "session_id": sess.session_id,
        "page_count": sess.page_count,
        "start_page": start,
        "end_page": end,
        "pages": items,
    }


@app.post("/pdf/{session_id}/render-page")
def render_pdf_page_image(
    session_id: str,
    payload: PdfRenderPageRequest,
    x_omr_token: str | None = Header(default=None, alias="X-OMR-Token"),
) -> dict[str, Any]:
    """Renders a single PDF page at crisp reading resolution (for theory boxes, posture charts, or diagrams without OMR)."""
    _verify_token(x_omr_token)
    sess = _get_pdf_session(session_id)
    if payload.page < 1 or payload.page > sess.page_count:
        raise HTTPException(
            status_code=400,
            detail=f"Page {payload.page} is out of bounds for this {sess.page_count}-page PDF.",
        )

    pdfium = _require_pdfium()
    doc = pdfium.PdfDocument(str(sess.pdf_path))
    try:
        page = doc[payload.page - 1]
        try:
            page_w_pt = max(1.0, float(page.get_width()))
            scale = max(0.5, min(4.0, payload.width / page_w_pt))
            bitmap = page.render(scale=scale)
            pil_img = bitmap.to_pil().convert("RGB")
            img_w, img_h = pil_img.size
            buf = io.BytesIO()
            pil_img.save(buf, format="JPEG", quality=payload.quality, optimize=True)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        finally:
            page.close()
    finally:
        doc.close()

    stem = sanitize_slug(Path(sess.filename).stem)
    return {
        "session_id": sess.session_id,
        "page": payload.page,
        "width": img_w,
        "height": img_h,
        "filename": f"{stem}_p{payload.page}.jpg",
        "data_url": f"data:image/jpeg;base64,{b64}",
    }


@app.post("/pdf/{session_id}/convert")
def convert_selected_pdf_pages(
    session_id: str,
    payload: PdfConvertPagesRequest,
    x_omr_token: str | None = Header(default=None, alias="X-OMR-Token"),
) -> dict[str, Any]:
    """Converts only the visually selected PDF pages (in exact selection order) via HOMR."""
    _verify_token(x_omr_token)
    sess = _get_pdf_session(session_id)

    valid_pages = [p for p in payload.pages if 1 <= p <= sess.page_count]
    if not valid_pages:
        raise HTTPException(
            status_code=400,
            detail=f"None of the selected pages exist in this {sess.page_count}-page PDF.",
        )

    started = time.perf_counter()
    workdir = Path(tempfile.mkdtemp(prefix="homr_pdf_run_"))
    try:
        page_paths = _rasterize_pdf_pages_to_pngs(
            sess.pdf_path, workdir, start_index=1, selected_pages=valid_pages
        )
        page_suffix = (
            f"p{valid_pages[0]}"
            if len(valid_pages) == 1
            else f"pp{valid_pages[0]}-{valid_pages[-1]}"
        )
        fallback_stem = f"{Path(sess.filename).stem}_{page_suffix}"
        return _execute_homr_on_pages(workdir, page_paths, payload.title, fallback_stem, started)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


@app.delete("/pdf/{session_id}")
def close_pdf_session(
    session_id: str,
    x_omr_token: str | None = Header(default=None, alias="X-OMR-Token"),
) -> dict[str, Any]:
    _verify_token(x_omr_token)
    with _PDF_LOCK:
        sess = _PDF_SESSIONS.pop(session_id, None)
    if sess:
        shutil.rmtree(sess.workdir, ignore_errors=True)
    return {"closed": True, "session_id": session_id}


@app.post("/convert")
async def convert_pages_json(
    files: list[UploadFile] = File(...),
    title: str | None = Form(default=None),
    pdf_pages: str | None = Form(default=None),
    x_omr_token: str | None = Header(default=None, alias="X-OMR-Token"),
) -> dict[str, Any]:
    _verify_token(x_omr_token)
    return await _run_homr_conversion(files, title, pdf_pages=pdf_pages)


@app.post("/convert/download")
async def convert_pages_download(
    files: list[UploadFile] = File(...),
    title: str | None = Form(default=None),
    pdf_pages: str | None = Form(default=None),
    x_omr_token: str | None = Header(default=None, alias="X-OMR-Token"),
) -> Response:
    _verify_token(x_omr_token)
    result = await _run_homr_conversion(files, title, pdf_pages=pdf_pages)
    return Response(
        content=result["musicxml"].encode("utf-8"),
        media_type="application/vnd.recordare.musicxml+xml; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{result["filename"]}"',
            "X-OMR-Pages": str(result["page_count"]),
            "X-OMR-Elapsed-Sec": str(result["elapsed_sec"]),
        },
    )
