#!/usr/bin/env python3
"""Nota download worker for Cloady.

The bot at home sends {file_id, total_size, duration, chunk_sec}; this
worker downloads the recording from Telegram over MTProto (fast line,
no 20MB cap), slices it into small opus chunks, and returns them as
one tar. Transcription/models stay at home; no model keys live here.

Secrets come ONLY from environment variables (Cloady Settings ->
Environment, marked secret): BOT_TOKEN, TG_API_ID, TG_API_HASH,
WORKER_SECRET. Nothing secret is in this file or the image.
"""
import asyncio
import hashlib
import hmac
import io
import json
import os
import secrets
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BOT_TOKEN = os.environ.get("BOT_TOKEN", "")
TG_API_ID = os.environ.get("TG_API_ID", "")
TG_API_HASH = os.environ.get("TG_API_HASH", "")
WORKER_SECRET = os.environ.get("WORKER_SECRET", "")
PORT = int(os.environ.get("PORT", "3000"))
MAX_BYTES = 300 * 1024 * 1024
OVERLAP_SEC = 5
# v6: no re-encode. Download, stream-COPY slice the original
# container, serve each slice on a short-lived HMAC-signed URL,
# Groq Whisper pulls it by URL from home. Re-encoding on 0.5 vCPU
# cost 48s (v4/v5 measured) and killed the download win.
V6_STORE = os.environ.get("V6_STORE", "/tmp/nota-v6")
V6_TTL_SEC = 1800
V6_MAX_SLICE = 20 * 1024 * 1024  # under Groq 25MB file cap
V6_EXTS = {".m4a", ".mp3", ".ogg", ".opus", ".wav", ".flac",
           ".mp4", ".webm", ".aac", ".mpeg", ".mpga"}
DL_CONCURRENCY = 4

_job_lock = threading.Lock()
_client = None
_client_lock = threading.Lock()

# ONE persistent event loop in its own thread for ALL Telegram work.
# Telethon binds its connection to the loop that created it; v2 used
# asyncio.run() per request, so the cached client was reused on a
# different loop and every part failed with "The asyncio event loop
# must not change after connection" (502, measured 2026-12-23).
_loop = asyncio.new_event_loop()
threading.Thread(target=_loop.run_forever, daemon=True,
                 name="nota-tg-loop").start()


def _run(coro, timeout=1800):
    return asyncio.run_coroutine_threadsafe(coro, _loop).result(timeout)


async def _tg_client():
    """One persistent MTProto client (bot auth). Lazy: /health works
    before Telegram is reachable. Session file on the container disk
    so a process restart does not re-run ImportBotAuthorization
    (repeated fresh bot auth hits a long FloodWait). MUST be awaited:
    the sync client.start() inside a running event loop raises
    'event loop is already running' — that was the v1 502 bug."""
    global _client
    if _client is not None and _client.is_connected():
        return _client
    from telethon import TelegramClient
    from telethon.sessions import SQLiteSession
    sess_dir = os.environ.get("SESSION_DIR", "/tmp/nota-worker")
    os.makedirs(sess_dir, exist_ok=True)
    client = TelegramClient(
        SQLiteSession(os.path.join(sess_dir, "mtproto.session")),
        int(TG_API_ID), TG_API_HASH,
        connection_retries=3, retry_delay=1, timeout=30,
        flood_sleep_threshold=0)
    await client.start(bot_token=BOT_TOKEN)
    _client = client
    return client


async def _download(file_id, dest, total_size):
    from pyrogram.file_id import FileId
    from telethon.tl.functions.upload import GetFileRequest
    from telethon.tl.types import InputDocumentFileLocation
    fid = FileId.decode(file_id)
    loc = InputDocumentFileLocation(
        id=fid.media_id, access_hash=fid.access_hash,
        file_reference=fid.file_reference or b"", thumb_size="")
    part = 1024 * 1024
    client = await _tg_client()
    fd = os.open(dest, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
    os.ftruncate(fd, total_size)
    done = [0]
    sem = asyncio.Semaphore(DL_CONCURRENCY)

    async def fetch(offset):
        expected = min(part, total_size - offset)
        last = None
        for attempt in range(10):
            try:
                async with sem:
                    res = await client(GetFileRequest(
                        location=loc, offset=offset, limit=part))
                data = res.bytes or b""
                if len(data) != expected:
                    raise RuntimeError(
                        f"short part {offset}: {len(data)}/{expected}")
                os.pwrite(fd, data, offset)
                done[0] += len(data)
                return
            except Exception as exc:  # noqa: BLE001 - retried below
                last = exc
                flood = getattr(exc, "seconds", 0) or 0
                if flood > 60 or attempt == 9:
                    break
                await asyncio.sleep(flood + 0.2 if flood
                                    else min(0.5 * 2 ** attempt, 4))
        raise RuntimeError(f"part at {offset} failed: {last}")

    try:
        async with asyncio.TaskGroup() as tg:
            for off in range(0, total_size, part):
                tg.create_task(fetch(off))
    finally:
        os.close(fd)
    if done[0] != total_size or os.path.getsize(dest) != total_size:
        raise RuntimeError(f"download incomplete {done[0]}/{total_size}")
    return total_size


def _probe_duration(src):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", src], capture_output=True, text=True,
        timeout=120)
    return float(out.stdout.strip() or 0)


def _chunk(src, workdir, duration, chunk_sec):
    """Opus 32k mono 16kHz chunks, same recipe as the home bot.

    v5 (2026-12-23): v4 re-decoded + re-filtered + re-encoded every
    5-min chunk sequentially on 0.5 vCPU = 48.22s for a 37-min file,
    making the worker slower end-to-end than local despite a faster
    download. Now ONE decode/filter/encode pass over the whole file,
    then each chunk is a stream-copy slice of the encoded file
    (opus frames are 20ms, so copy cuts stay accurate; the 5s
    overlap absorbs any residual offset). Falls back to the v4
    per-chunk encode if the single pass or a slice fails."""
    starts = list(range(0, max(int(duration), 1), chunk_sec)) or [0]
    full = os.path.join(workdir, "full.ogg")
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-threads", "0",
             "-i", src, "-vn", "-af",
             "highpass=f=80,dynaudnorm=f=250:g=15",
             "-ac", "1", "-ar", "16000", "-c:a", "libopus",
             "-b:a", "32k", "-compression_level", "0",
             "-application", "voip", full],
            check=True, capture_output=True, timeout=1800)
        if os.path.getsize(full) <= 1024:
            raise RuntimeError("single-pass encode empty")

        def slice_one(item):
            i, content_start = item
            start = max(0, content_start - OVERLAP_SEC) if i else 0
            path = os.path.join(workdir, f"chunk_{i:03d}.ogg")
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error",
                 "-ss", str(start),
                 "-t", str(chunk_sec + 2 * OVERLAP_SEC),
                 "-i", full, "-vn", "-c", "copy", path],
                check=True, capture_output=True, timeout=600)
            return path, start, content_start

        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=4) as ex:
            chunks = list(ex.map(slice_one, enumerate(starts)))
        chunks = [c for c in chunks if os.path.getsize(c[0]) > 1024]
        if len(chunks) != len(starts):
            raise RuntimeError(
                f"copy slices {len(chunks)}/{len(starts)}")
        os.remove(full)
        return chunks
    except Exception as exc:  # noqa: BLE001 - v4 fallback below
        print(f"v5 single-pass chunking failed ({exc}); "
              "per-chunk encode fallback", flush=True)
        try:
            os.remove(full)
        except OSError:
            pass
    chunks = []
    for i, content_start in enumerate(starts):
        start = max(0, content_start - OVERLAP_SEC) if i else 0
        path = os.path.join(workdir, f"chunk_{i:03d}.ogg")
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-threads", "1",
             "-ss", str(start), "-t", str(chunk_sec + 2 * OVERLAP_SEC),
             "-i", src, "-vn", "-af",
             "highpass=f=80,dynaudnorm=f=250:g=15",
             "-ac", "1", "-ar", "16000", "-c:a", "libopus",
             "-b:a", "32k", "-compression_level", "0",
             "-application", "voip", path],
            check=True, capture_output=True, timeout=1800)
        if os.path.getsize(path) > 1024:
            chunks.append((path, start, content_start))
    if not chunks:
        raise RuntimeError("no chunks produced")
    return chunks


def _sign(job, name, exp):
    msg = f"{job}/{name}/{exp}".encode()
    return hmac.new(WORKER_SECRET.encode(), msg,
                    hashlib.sha256).hexdigest()


def _v6_cleanup_old():
    try:
        now = time.time()
        for entry in os.listdir(V6_STORE):
            path = os.path.join(V6_STORE, entry)
            if os.path.isdir(path) and \
                    now - os.path.getmtime(path) > V6_TTL_SEC:
                shutil.rmtree(path, ignore_errors=True)
    except OSError:
        pass


def prepare_v6(file_id, total_size, duration, chunk_sec, ext):
    """Download + copy-slice, NO encode. Returns signed chunk URLs."""
    t0 = time.time()
    ext = ext.lower() if ext and ext.lower() in V6_EXTS else ".m4a"
    os.makedirs(V6_STORE, exist_ok=True)
    _v6_cleanup_old()
    job = secrets.token_hex(12)
    workdir = os.path.join(V6_STORE, job)
    os.makedirs(workdir)
    try:
        src = os.path.join(workdir, "source" + ext)
        _run(_download(file_id, src, total_size))
        t_dl = time.time()
        real_duration = _probe_duration(src) or duration or chunk_sec
        # Keep every slice under Groq's file cap whatever the bitrate.
        bps = total_size / max(real_duration, 1)
        eff = int(min(chunk_sec, max(60, V6_MAX_SLICE / max(bps, 1))))
        starts = list(range(0, max(int(real_duration), 1), eff)) or [0]

        def slice_one(item):
            i, content_start = item
            start = max(0, content_start - OVERLAP_SEC) if i else 0
            name = f"chunk_{i:03d}{ext}"
            path = os.path.join(workdir, name)
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-ss", str(start),
                 "-t", str(eff + 2 * OVERLAP_SEC), "-i", src,
                 "-vn", "-c", "copy", path],
                check=True, capture_output=True, timeout=600)
            return name, path, start, content_start

        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=4) as ex:
            slices = list(ex.map(slice_one, enumerate(starts)))
        os.remove(src)
        t_slice = time.time()
        exp = int(time.time()) + V6_TTL_SEC
        chunks = []
        for name, path, start, content_start in slices:
            size = os.path.getsize(path)
            if size <= 1024:
                raise RuntimeError(f"empty slice {name}")
            sig = _sign(job, name, exp)
            chunks.append({
                "name": name, "start": start,
                "content_start": content_start, "size": size,
                "path": f"/file/{job}/{name}?exp={exp}&sig={sig}"})
        return {"job": job, "version": 6, "ext": ext,
                "duration": real_duration, "chunk_sec": eff,
                "chunks": chunks,
                "timings": {
                    "download_sec": round(t_dl - t0, 2),
                    "slice_sec": round(t_slice - t_dl, 2),
                    "total_sec": round(time.time() - t0, 2),
                    "chunks": len(chunks)}}
    except Exception:
        shutil.rmtree(workdir, ignore_errors=True)
        raise



def process(file_id, total_size, duration, chunk_sec):
    """Returns (tar_bytes, timings_dict)."""
    t0 = time.time()
    workdir = tempfile.mkdtemp(prefix="nota-worker-")
    try:
        src = os.path.join(workdir, "source.bin")
        _run(_download(file_id, src, total_size))
        t_dl = time.time()
        real_duration = _probe_duration(src) or duration or chunk_sec
        chunks = _chunk(src, workdir, real_duration, chunk_sec)
        t_chunk = time.time()
        os.remove(src)
        meta = {"chunk_sec": chunk_sec, "ext": ".ogg",
                "duration": real_duration,
                "chunks": [{"name": os.path.basename(p), "start": s,
                            "content_start": c}
                           for p, s, c in chunks]}
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            info = tarfile.TarInfo("chunk_meta.json")
            data = json.dumps(meta).encode()
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
            for path, _s, _c in chunks:
                tar.add(path, arcname=os.path.basename(path))
        timings = {"download_sec": round(t_dl - t0, 2),
                   "chunk_sec_time": round(t_chunk - t_dl, 2),
                   "total_sec": round(time.time() - t0, 2),
                   "chunks": len(chunks),
                   "tar_bytes": len(buf.getvalue())}
        return buf.getvalue(), timings
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # never log headers/secrets
        print(f"{self.command} {self.path.split('?')[0]}", flush=True)

    def _send_json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _authorized(self):
        if not WORKER_SECRET:
            return False
        given = self.headers.get("Authorization", "")
        return hmac.compare_digest(given, f"Bearer {WORKER_SECRET}")

    def do_GET(self):
        route = self.path.split("?")[0]
        if route.startswith("/file/"):
            parts = route.split("/")
            if len(parts) != 4:
                return self._send_json(404, {"error": "not found"})
            _e, _f, job, name = parts
            if not all(c in "0123456789abcdef" for c in job) or \
                    "/" in name or ".." in name:
                return self._send_json(404, {"error": "not found"})
            qs = urllib.parse.parse_qs(
                urllib.parse.urlparse(self.path).query)
            try:
                exp = int((qs.get("exp") or ["0"])[0])
            except ValueError:
                exp = 0
            sig = (qs.get("sig") or [""])[0]
            if exp < time.time() or not hmac.compare_digest(
                    sig, _sign(job, name, exp)):
                return self._send_json(403, {"error": "link expired"})
            path = os.path.join(V6_STORE, job, name)
            if not os.path.isfile(path):
                return self._send_json(404, {"error": "not found"})
            size = os.path.getsize(path)
            ext = os.path.splitext(name)[1].lower()
            ctype = {".m4a": "audio/mp4", ".mp3": "audio/mpeg",
                     ".ogg": "audio/ogg", ".opus": "audio/ogg",
                     ".wav": "audio/wav", ".flac": "audio/flac",
                     ".aac": "audio/aac", ".mp4": "video/mp4",
                     ".webm": "audio/webm"}.get(ext, "audio/mp4")
            start, end, code = 0, size - 1, 200
            rng = self.headers.get("Range", "")
            if rng.startswith("bytes="):
                try:
                    a, _d, b = rng[6:].partition("-")
                    start = int(a) if a else 0
                    end = int(b) if b else size - 1
                    end = min(end, size - 1)
                    if start > end:
                        raise ValueError
                    code = 206
                except ValueError:
                    return self._send_json(416, {"error": "bad range"})
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Accept-Ranges", "bytes")
            if code == 206:
                self.send_header(
                    "Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            with open(path, "rb") as fh:
                fh.seek(start)
                left = end - start + 1
                while left > 0:
                    block = fh.read(min(1024 * 1024, left))
                    if not block:
                        break
                    self.wfile.write(block)
                    left -= len(block)
            return
        if self.path.split("?")[0] == "/diag":
            if not self._authorized():
                return self._send_json(401, {"error": "unauthorized"})
            async def _diag():
                global _client
                client = await _tg_client()
                me = await client.get_me()
                out = {"tg_ok": True,
                       "bot": getattr(me, "username", None)}
                # Client stays cached on the persistent loop.
                return out
            try:
                return self._send_json(200, _run(_diag(), timeout=120))
            except Exception as exc:  # noqa: BLE001
                detail = f"{type(exc).__name__}: {exc}"[:240]
                for secret in (BOT_TOKEN, TG_API_HASH, WORKER_SECRET):
                    if secret:
                        detail = detail.replace(secret, "***")
                return self._send_json(502, {"tg_ok": False,
                                             "detail": detail})
        if self.path.split("?")[0] == "/health":
            ready = bool(BOT_TOKEN and TG_API_ID and TG_API_HASH
                         and WORKER_SECRET)
            self._send_json(200, {"ok": True, "ready": ready,
                                  "service": "nota-download-worker", "version": 6})
        else:
            self._send_json(404, {"error": "not found"})

    def _wisp_proxy(self, route, payload):
        """Forward to the Wispbyte worker (2026-12-23). It has no
        TLS hostname, so the Secure Vault surrogate cannot call it
        directly; this worker already holds the same WORKER_SECRET
        in its environment and forwards prepare/cleanup. Slice URLs
        in the reply point at Wispbyte itself for Groq to pull."""
        base = os.environ.get(
            "WISP_BASE", "http://78.154.103.62:9124").rstrip("/")
        target = "/prepare" if route == "/wisp-prepare" else "/cleanup"
        req = urllib.request.Request(
            base + target, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {WORKER_SECRET}"},
            method="POST")
        try:
            with urllib.request.urlopen(req, timeout=900) as resp:
                return resp.status, json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            try:
                body = json.loads(exc.read().decode())
            except Exception:
                body = {"error": "wispbyte http error"}
            return exc.code, body

    def do_POST(self):
        route = self.path.split("?")[0]
        if route in ("/wisp-prepare", "/wisp-cleanup"):
            if not self._authorized():
                return self._send_json(401, {"error": "unauthorized"})
            try:
                length = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(length) or b"{}")
            except Exception:
                return self._send_json(400, {"error": "bad request"})
            try:
                status, body = self._wisp_proxy(route, payload)
            except Exception as exc:  # noqa: BLE001
                detail = f"{type(exc).__name__}: {exc}"[:200]
                if WORKER_SECRET:
                    detail = detail.replace(WORKER_SECRET, "***")
                return self._send_json(
                    502, {"error": "wispbyte unreachable",
                          "detail": detail})
            return self._send_json(status, body)
        if route in ("/prepare", "/cleanup"):
            if not self._authorized():
                return self._send_json(401, {"error": "unauthorized"})
            try:
                length = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(length) or b"{}")
            except Exception:
                return self._send_json(400, {"error": "bad request"})
            if route == "/cleanup":
                job = str(payload.get("job") or "")
                if job and all(c in "0123456789abcdef" for c in job):
                    shutil.rmtree(os.path.join(V6_STORE, job),
                                  ignore_errors=True)
                return self._send_json(200, {"ok": True})
            try:
                file_id = str(payload["file_id"])
                total_size = int(payload["total_size"])
                duration = float(payload.get("duration") or 0)
                chunk_sec = int(payload.get("chunk_sec") or 300)
                ext = str(payload.get("ext") or ".m4a")
            except Exception:
                return self._send_json(400, {"error": "bad request"})
            if not (0 < total_size <= MAX_BYTES) or \
                    chunk_sec not in (300, 600):
                return self._send_json(400, {"error": "out of range"})
            if not _job_lock.acquire(blocking=False):
                return self._send_json(429, {"error": "busy"})
            try:
                result = prepare_v6(file_id, total_size, duration,
                                    chunk_sec, ext)
            except Exception as exc:  # noqa: BLE001
                print(f"prepare failed: {type(exc).__name__}: {exc}",
                      flush=True)
                inner = exc
                while isinstance(inner, BaseExceptionGroup) and \
                        inner.exceptions:
                    inner = inner.exceptions[0]
                detail = f"{type(inner).__name__}: {inner}"[:240]
                for secret in (BOT_TOKEN, TG_API_HASH, WORKER_SECRET):
                    if secret:
                        detail = detail.replace(secret, "***")
                return self._send_json(502, {"error": "prepare failed",
                                             "detail": detail})
            finally:
                _job_lock.release()
            return self._send_json(200, result)
        if self.path.split("?")[0] != "/process":
            return self._send_json(404, {"error": "not found"})
        if not self._authorized():
            return self._send_json(401, {"error": "unauthorized"})
        try:
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length) or b"{}")
            file_id = str(payload["file_id"])
            total_size = int(payload["total_size"])
            duration = float(payload.get("duration") or 0)
            chunk_sec = int(payload.get("chunk_sec") or 600)
        except Exception:
            return self._send_json(400, {"error": "bad request"})
        if not (0 < total_size <= MAX_BYTES) or chunk_sec not in (300, 600):
            return self._send_json(400, {"error": "out of range"})
        if not _job_lock.acquire(blocking=False):
            return self._send_json(429, {"error": "busy"})
        try:
            tar_bytes, timings = process(file_id, total_size, duration,
                                         chunk_sec)
        except Exception as exc:  # noqa: BLE001 - reported, bot falls back
            print(f"process failed: {type(exc).__name__}: {exc}",
                  flush=True)
            inner = exc
            while isinstance(inner, BaseExceptionGroup) and inner.exceptions:
                inner = inner.exceptions[0]
            detail = f"{type(inner).__name__}: {inner}"[:240]
            for secret in (BOT_TOKEN, TG_API_HASH, WORKER_SECRET):
                if secret:
                    detail = detail.replace(secret, "***")
            return self._send_json(502, {"error": "process failed",
                                         "detail": detail})
        finally:
            _job_lock.release()
        self.send_response(200)
        self.send_header("Content-Type", "application/x-tar")
        self.send_header("Content-Length", str(len(tar_bytes)))
        for key, value in timings.items():
            self.send_header(f"X-Nota-{key}", str(value))
        self.end_headers()
        self.wfile.write(tar_bytes)


if __name__ == "__main__":
    print(f"nota-download-worker listening on :{PORT}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
