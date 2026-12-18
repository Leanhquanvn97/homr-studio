# HOMR Studio

A self-hosted, Dockerized **Web UI & REST API** for multi-page **Optical Music Recognition (OMR)** powered by [`liebharc/homr`](https://github.com/liebharc/homr).

Drop or snap **multiple pages of sheet music** (PNG, JPG, WEBP, or multi-page PDFs), reorder pages in your browser or phone, accelerate inference on your **NVIDIA CUDA GPU** (or CPU), and get a clean, merged **`.musicxml`** file ready for **MuseScore**, **Dorico**, **Sibelius**, or **Cadence Piano**.

## Features
- **Visual Book PDF Page Selector:** Upload a full piano method book PDF once, browse fast JPEG page thumbnails (Prev/Next + Jump to page #), click only the exact sheet music pages in order, and convert just those pages to MusicXML without re-uploading the book.
- **Multi-page scores out of the box:** Upload multiple sheet images or multi-page PDFs (rasterized at 260 DPI with `pypdfium2`) and reorder pages before stitching them into a single `.musicxml`.
- **Phone camera ready:** Automatically applies EXIF orientation rotation (`Pillow`) and optional built-in **Cloudflare HTTPS Quick Tunnel** so mobile browsers can connect over HTTPS without mixed-content errors.
- **NVIDIA CUDA GPU & CPU support:** Uses `homr[cuda]` (`onnxruntime-gpu`, CUDA 12.4 + cuDNN) by default with a 1-flag CPU override (`docker-compose.cpu.yml`).
- **Built-in Web UI + OpenAPI REST API:** Use the standalone browser UI at `http://localhost:8100/` or integrate any app via `POST /convert`, `POST /convert/download`, and `GET /health` (Swagger docs at `/docs`).
- **Optional shared token auth:** Protect tunneled endpoints via `OMR_SHARED_TOKEN` (`X-OMR-Token` header).

## Quick Start

### 1. NVIDIA GPU (Windows PowerShell)
```powershell
.\scripts\start.ps1 -Build
```
*(After the first build, run `.\scripts\start.ps1`. HOMR model weights are persisted in the `homr_cache` Docker volume.)*

### 2. NVIDIA GPU + Mobile HTTPS Tunnel (For Android / iOS Browsers)
```powershell
.\scripts\start.ps1 -Tunnel -Build -Token "choose-a-secret-pin"
```
This prints a live `https://xxxx.trycloudflare.com` URL you can open directly on your phone or paste into an app like **Cadence Piano**.

### 3. Linux / macOS
```bash
# NVIDIA GPU
./scripts/start.sh --build

# CPU-only (macOS / no NVIDIA GPU)
./scripts/start.sh --cpu --build

# With HTTPS phone tunnel
OMR_SHARED_TOKEN="choose-a-secret-pin" ./scripts/start.sh --tunnel
```

### 4. Windows Folder Batch CLI
Convert a folder of ordered sheet images or a PDF straight to `.musicxml`:
```powershell
.\scripts\convert-folder.ps1 -Inputs "C:\Sheets\MySong\" -Title "My Song"
```

## REST API

### `GET /health`
Returns engine readiness and active ONNX Runtime providers (`CUDAExecutionProvider` vs `CPUExecutionProvider`).

### `POST /pdf/open`, `POST /pdf/{session_id}/thumbs`, `POST /pdf/{session_id}/convert`, `DELETE /pdf/{session_id}`
Stateful visual Book PDF session endpoints (30-min TTL) so clients can upload a book PDF once, paginate cached JPEG thumbnails (`start_page`, `count`, `thumb_width`), and convert only visually selected 1-based page numbers (`{ "pages": [20, 21], "title": "Ode to Joy" }`) in exact click order.

### `POST /convert`
Multipart form upload (`files` repeated in page order, optional `title`, optional `pdf_pages` like `"20,21"` or `"14-16"`), returns JSON:
```bash
curl -X POST http://localhost:8100/convert \
  -H "X-OMR-Token: your-pin" \
  -F "title=Nocturne Op 9 No 2" \
  -F "files=@page1.jpg" \
  -F "files=@page2.jpg"
```

Response:
```json
{
  "musicxml": "<?xml version=\"1.0\" ...>",
  "filename": "Nocturne_Op_9_No_2.musicxml",
  "title": "Nocturne Op 9 No 2",
  "page_count": 2,
  "elapsed_sec": 6.42,
  "cuda_used": true,
  "providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
  "warnings": []
}
```

### `POST /convert/download`
Same multipart parameters as `/convert`, returning the raw `.musicxml` file directly as an attachment:
```bash
curl -X POST http://localhost:8100/convert/download \
  -F "files=@song.pdf" \
  -o song.musicxml
```

## Configuration (`.env`)
Copy `.env.example` to `.env` to customize port, token auth, CORS origins, or per-page timeout.

## License & Upstream Attribution
- **HOMR Studio** (this repository's web UI, FastAPI wrapper, Dockerfiles, and scripts) is released under the **MIT License** (see [LICENSE](./LICENSE)).
- This project installs and invokes the upstream **[`liebharc/homr`](https://github.com/liebharc/homr)** Optical Music Recognition engine at build/runtime:
  - `homr` code is licensed under **GNU AGPL-3.0** (with an upstream additional permission; see `liebharc/homr`'s `LICENSE_FAQ.md`).
  - `homr` pretrained model weights are licensed under **CC BY-SA 4.0**.
