"""A small Hugging Face Hub client over plain HTTPS (httpx only, no huggingface_hub).

Used by deploy/publish.py on the laptop, and inside the Space container by
entrypoint.sh (snapshot download) and log_sync.py (query-log backup).

    python deploy/hf_http.py download dataset Rutwik45/esg-rag-index esg.dump /tmp/esg.dump

Endpoints, from https://huggingface.co/.well-known/openapi.json and the Git LFS
batch API that the Hub keeps for non-Xet clients (uploads made this way are
migrated to Xet storage by the Hub):
  GET  /api/whoami-v2
  POST /api/repos/create                          409 = already exists
  POST /api/{type}s/{ns}/{name}/preupload/{rev}   -> uploadMode "lfs" | "regular" per file
  POST /{prefix}{ns}/{name}.git/info/lfs/objects/batch   LFS upload actions (basic or multipart)
  POST /api/{type}s/{ns}/{name}/commit/{rev}      NDJSON: header, file (base64), lfsFile (sha256 oid)
  POST /api/spaces/{ns}/{name}/secrets | variables       upsert {key, value, description}
  GET  /{prefix}{ns}/{name}/resolve/{rev}/{path}  download (redirects to the CDN)

The token is sent only to the Hub's own host, never to the presigned storage
URLs that LFS uploads and downloads are redirected to.
"""

import base64
import hashlib
import json
import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
REPO_PREFIX = {"model": "", "dataset": "datasets/", "space": "spaces/"}
LFS_HEADERS = {"Accept": "application/vnd.git-lfs+json", "Content-Type": "application/vnd.git-lfs+json"}


class HubError(RuntimeError):
    pass


@dataclass(frozen=True)
class Upload:
    path_in_repo: str
    data: bytes

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Hub:
    def __init__(self, token: str, endpoint: str = ENDPOINT, timeout: float = 120) -> None:
        self._token = token
        self.endpoint = endpoint.rstrip("/")
        self._host = urlsplit(self.endpoint).netloc
        self.client = httpx.Client(timeout=timeout, follow_redirects=True)

    def __repr__(self) -> str:  # keep the token out of tracebacks
        return f"Hub({self.endpoint!r})"

    def _auth(self, url: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._token}"} if urlsplit(url).netloc == self._host else {}

    def _request(self, method: str, url: str, ok: tuple[int, ...] = (), **kw: Any) -> httpx.Response:
        if url.startswith("/"):
            url = self.endpoint + url
        headers = {**kw.pop("headers", {}), **self._auth(url)}
        resp = self.client.request(method, url, headers=headers, **kw)
        if resp.is_error and resp.status_code not in ok:
            raise HubError(f"{method} {urlsplit(url).path} -> HTTP {resp.status_code}: {resp.text[:300]}")
        return resp

    # ------------------------------------------------------------ account and repos

    def whoami(self) -> dict[str, Any]:
        return self._request("GET", "/api/whoami-v2").json()

    def create_repo(self, repo_id: str, repo_type: str, private: bool, **extra: Any) -> bool:
        """True if created, False if it already existed (its settings are left as they are)."""
        namespace, name = repo_id.split("/", 1)
        body = {"type": repo_type, "name": name, "organization": namespace, "private": private, **extra}
        resp = self._request("POST", "/api/repos/create", ok=(409,), json=body)
        return resp.status_code != 409

    def upsert_space_setting(self, repo_id: str, kind: str, key: str, value: str, description: str = "") -> None:
        """kind: "secrets" or "variables"."""
        self._request("POST", f"/api/spaces/{repo_id}/{kind}", json={"key": key, "value": value, "description": description})

    # ------------------------------------------------------------ upload

    def upload(self, repo_id: str, repo_type: str, files: list[Upload], message: str, revision: str = "main") -> str:
        """One commit with every file; large/binary ones go through LFS as the Hub decides. Returns the commit URL."""
        modes: dict[str, str] = {}
        for start in range(0, len(files), 500):
            batch = files[start : start + 500]
            resp = self._request(
                "POST", f"/api/{repo_type}s/{repo_id}/preupload/{revision}",
                json={"files": [{"path": f.path_in_repo, "size": len(f.data), "sample": base64.b64encode(f.data[:512]).decode()} for f in batch]},
            )
            modes |= {x["path"]: x["uploadMode"] for x in resp.json()["files"]}

        lines: list[dict[str, Any]] = [{"key": "header", "value": {"summary": message}}]
        for f in files:
            if modes.get(f.path_in_repo) == "lfs":
                self._lfs_upload(repo_id, repo_type, f, revision)
                lines.append({"key": "lfsFile", "value": {"path": f.path_in_repo, "algo": "sha256", "oid": f.sha256, "size": len(f.data)}})
            else:
                lines.append({"key": "file", "value": {"path": f.path_in_repo, "encoding": "base64", "content": base64.b64encode(f.data).decode()}})
        resp = self._request(
            "POST", f"/api/{repo_type}s/{repo_id}/commit/{revision}",
            content="\n".join(json.dumps(x) for x in lines).encode(), headers={"Content-Type": "application/x-ndjson"},
            timeout=600,
        )
        return resp.json().get("commitUrl", "")

    def _lfs_upload(self, repo_id: str, repo_type: str, f: Upload, revision: str) -> None:
        oid, size = f.sha256, len(f.data)
        resp = self._request(
            "POST", f"/{REPO_PREFIX[repo_type]}{repo_id}.git/info/lfs/objects/batch", headers=LFS_HEADERS,
            json={"operation": "upload", "transfers": ["basic", "multipart"], "hash_algo": "sha256",
                  "objects": [{"oid": oid, "size": size}], "ref": {"name": revision}},
        )
        obj = resp.json()["objects"][0]
        if "error" in obj:
            raise HubError(f"LFS refused {f.path_in_repo}: {obj['error']}")
        actions = obj.get("actions") or {}
        upload = actions.get("upload")
        if upload is None:
            return  # the Hub already has this content
        header = upload.get("header") or {}
        chunk_size = int(header.get("chunk_size", 0) or 0)
        if chunk_size:
            parts = sorted((int(k), url) for k, url in header.items() if k.isdigit())
            etags = []
            for number, url in parts:
                chunk = f.data[(number - 1) * chunk_size : number * chunk_size]
                put = self._request("PUT", url, content=chunk, timeout=600)
                etags.append({"partNumber": number, "etag": put.headers["etag"]})
            self._request("POST", upload["href"], headers=LFS_HEADERS, json={"oid": oid, "parts": etags})
        else:
            # bytes, not a file object: presigned storage URLs reject chunked uploads.
            self._request("PUT", upload["href"], content=f.data, timeout=600)
        verify = actions.get("verify")
        if verify:
            self._request("POST", verify["href"], headers={**LFS_HEADERS, **(verify.get("header") or {})}, json={"oid": oid, "size": size})

    # ------------------------------------------------------------ download

    def download(self, repo_id: str, repo_type: str, path: str, dest: Path, revision: str = "main") -> bool:
        """Stream a repo file to dest (atomically). False if the file does not exist."""
        url = f"{self.endpoint}/{REPO_PREFIX[repo_type]}{repo_id}/resolve/{revision}/{path}"
        tmp = dest.with_name(dest.name + ".part")
        dest.parent.mkdir(parents=True, exist_ok=True)
        # httpx drops the Authorization header when the CDN redirect leaves the Hub's host.
        with self.client.stream("GET", url, headers=self._auth(url), timeout=httpx.Timeout(600, connect=10)) as resp:
            if resp.status_code == 404:
                return False
            if resp.is_error:
                resp.read()
                raise HubError(f"download {path} -> HTTP {resp.status_code}: {resp.text[:300]}")
            with open(tmp, "wb") as out:
                for block in resp.iter_bytes(1 << 20):
                    out.write(block)
        tmp.replace(dest)
        return True


def token_from(env: Mapping[str, str] = os.environ) -> str:
    token = env.get("HF_TOKEN", "")
    if not token:
        raise SystemExit("HF_TOKEN is not set")
    return token


def main(argv: list[str]) -> None:
    if len(argv) != 6 or argv[1] != "download":
        raise SystemExit("usage: hf_http.py download <dataset|model|space> <namespace/name> <path in repo> <dest>")
    _, _, repo_type, repo_id, path, dest = argv
    if not Hub(token_from()).download(repo_id, repo_type, path, Path(dest)):
        raise SystemExit(f"{path} not found in {repo_type} {repo_id}")


if __name__ == "__main__":
    main(sys.argv)
