#!/usr/bin/env python3
"""
Pure-stdlib HTTP client for communicating with `scripts/ncaa/compute_server.py`.

Used by `app.py` (including on pip-only Streamlit Community Cloud) to delegate
full PyRosetta / Psi4 QM / AmberTools / OpenMM jobs to a user-hosted Mac or
Ubuntu compute worker over HTTPS + Bearer token.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any


class RemoteWorkerError(RuntimeError):
    """Raised when the remote compute worker returns an error or is unreachable."""


class RemoteWorkerClient:
    def __init__(self, base_url: str, token: str, timeout: float = 30.0) -> None:
        self.base_url = base_url.strip().rstrip("/")
        self.token = token.strip()
        self.timeout = timeout
        if not self.base_url.startswith(("http://", "https://")):
            raise ValueError("Backend URL must start with http:// or https://")

    def _headers(self, json_body: bool = False) -> dict[str, str]:
        h = {
            "Authorization": f"Bearer {self.token}",
            "User-Agent": "Rosetta-ncAA-MD-Streamlit-streamlit/1.0",
        }
        if json_body:
            h["Content-Type"] = "application/json"
        return h

    def _request_json(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        # Retry idempotent GET polling calls briefly on transient tunnel hiccups/timeouts
        max_attempts = 3 if method == "GET" else 1
        last_exc: Exception | None = None
        for attempt in range(max_attempts):
            req = urllib.request.Request(
                url,
                data=data,
                headers=self._headers(json_body=(payload is not None)),
                method=method,
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    raw = resp.read().decode("utf-8")
                    return json.loads(raw) if raw else {}
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")
                try:
                    msg = json.loads(err_body).get("error", err_body)
                except Exception:
                    msg = err_body or str(exc)
                # Retry transient 502/503/504 gateway errors on GET
                if method == "GET" and exc.code in (502, 503, 504) and attempt + 1 < max_attempts:
                    last_exc = RemoteWorkerError(f"HTTP {exc.code}: {msg}")
                    time.sleep(0.8 * (attempt + 1))
                    continue
                raise RemoteWorkerError(f"HTTP {exc.code}: {msg}") from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                reason = getattr(exc, "reason", str(exc))
                last_exc = RemoteWorkerError(f"Cannot reach backend {self.base_url}: {reason}")
                if attempt + 1 < max_attempts:
                    time.sleep(0.8 * (attempt + 1))
                    continue
                raise last_exc from exc
        assert last_exc is not None
        raise last_exc

    def health(self) -> dict[str, Any]:
        return self._request_json("GET", "/health")

    def capabilities(self) -> dict[str, Any]:
        return self._request_json("GET", "/capabilities")

    def list_jobs(self) -> list[dict[str, Any]]:
        return self._request_json("GET", "/jobs").get("jobs", [])

    def get_job(self, job_id: str) -> dict[str, Any]:
        return self._request_json("GET", f"/jobs/{job_id}")

    def submit_pipeline(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request_json("POST", "/jobs/pipeline", payload)

    def submit_bench(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request_json("POST", "/jobs/bench", payload)

    def submit_dock(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request_json("POST", "/jobs/dock", payload)

    def submit_flexpepdock(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request_json("POST", "/jobs/flexpepdock", payload)

    def submit_complex_md(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request_json("POST", "/jobs/complex_md", payload)

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        return self._request_json("POST", f"/jobs/{job_id}/cancel", {})

    def download_bundle_zip(self, job_id: str) -> bytes:
        url = f"{self.base_url}/jobs/{job_id}/bundle.zip"
        req = urllib.request.Request(url, headers=self._headers(), method="GET")
        try:
            with urllib.request.urlopen(req, timeout=max(30.0, self.timeout)) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise RemoteWorkerError(f"HTTP {exc.code}: {err_body}") from exc
        except urllib.error.URLError as exc:
            raise RemoteWorkerError(f"Cannot reach backend {self.base_url}: {exc.reason}") from exc
