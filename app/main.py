from __future__ import annotations

import os
import re
import secrets
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response
from PIL import Image, ImageOps

MAX_FILES = int(os.environ.get("HOMR_MAX_FILES", "30"))
MAX_TOTAL_PAGES = int(os.environ.get("HOMR_MAX_TOTAL_PAGES", "40"))
MAX_FILE_BYTES = int(os.environ.get("HOMR_MAX_FILE_MB", "20")) * 1024 * 1024
ALLOWED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
ALLOWED_PDF_EXTS = {".pdf"}

HOMR_TIMEOUT_PER_PAGE_SEC = int(os.environ.get("HOMR_TIMEOUT_PER_PAGE_SEC", "180"))
STATIC_INDEX_PATH = Path(__file__).resolve().parent / "static" / "index.html"


def _parse_cors_origins() -> list[str]:
    raw = os.environ.get("CORS_ORIGINS", "*").strip()
    if not raw or raw == "*":
        return ["*"]
    return [o.strip() for o in raw.split(",") if o.strip()]


app = FastAPI(
    title="HOMR Studio — Multi-Page Sheet Music OMR Server",
    version="0.1.0",
    description=(
        "Self-hosted GPU/CPU multi-page Optical Music Recognition (OMR) Web UI & REST API "
        "powered by liebharc/homr. Converts ordered sheet photos and PDFs into MusicXML."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_parse_cors_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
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


def _rasterize_pdf_to_pngs(pdf_bytes: bytes, workdir: Path, start_index: int) -> list[Path]:
    """Renders every page of an uploaded PDF to 260 DPI RGB PNG images for HOMR."""
    try:
        import pypdfium2 as pdfium  # type: ignore[import-not-found]
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"PDF support requires pypdfium2 in this environment: {exc}",
        ) from exc

    pages: list[Path] = []
    doc = pdfium.PdfDocument(pdf_bytes)
    try:
        scale = 260.0 / 72.0
        for idx in range(len(doc)):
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


async def _run_homr_conversion(
    files: list[UploadFile],
    title: str | None,
) -> dict[str, Any]:
    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one sheet music photo or PDF.")
    if len(files) > MAX_FILES:
        raise HTTPException(status_code=400, detail=f"Too many files (max {MAX_FILES}).")

    homr_bin = shutil.which("homr")
    if not homr_bin:
        raise HTTPException(status_code=500, detail="homr CLI is not installed in this environment.")

    started = time.perf_counter()
    providers, cuda_ok = _detect_onnx_providers()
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
                pdf_pages = _rasterize_pdf_to_pngs(data, workdir, start_index=len(page_paths) + 1)
                page_paths.extend(pdf_pages)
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

        if not page_paths:
            raise HTTPException(status_code=400, detail="No valid sheet music pages were found.")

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
        output_stem = sanitize_slug(title or first_stem)

        return {
            "musicxml": musicxml_text,
            "filename": f"{output_stem}.musicxml",
            "title": (title or first_stem.replace("_", " ").replace("-", " ").title()).strip(),
            "page_count": len(page_paths),
            "elapsed_sec": elapsed_sec,
            "cuda_used": cuda_ok,
            "providers": providers,
            "warnings": [],
        }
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
    }


@app.post("/convert")
async def convert_pages_json(
    files: list[UploadFile] = File(...),
    title: str | None = Form(default=None),
    x_omr_token: str | None = Header(default=None, alias="X-OMR-Token"),
) -> dict[str, Any]:
    _verify_token(x_omr_token)
    return await _run_homr_conversion(files, title)


@app.post("/convert/download")
async def convert_pages_download(
    files: list[UploadFile] = File(...),
    title: str | None = Form(default=None),
    x_omr_token: str | None = Header(default=None, alias="X-OMR-Token"),
) -> Response:
    _verify_token(x_omr_token)
    result = await _run_homr_conversion(files, title)
    return Response(
        content=result["musicxml"].encode("utf-8"),
        media_type="application/vnd.recordare.musicxml+xml; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{result["filename"]}"',
            "X-OMR-Pages": str(result["page_count"]),
            "X-OMR-Elapsed-Sec": str(result["elapsed_sec"]),
        },
    )
