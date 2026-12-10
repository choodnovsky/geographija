"""
Хранение кэша геокодинга и ручных координат в ветке GitHub-репозитория.

Зачем: в Streamlit Community Cloud файловая система временная — после перезапуска
cache/geocode.csv и manual_coords.csv пропали бы. Поэтому при старте они
скачиваются из ветки `data`, а после изменений — коммитятся обратно.

Отдельная ветка, а не master: Streamlit Cloud перезапускает приложение при каждом
коммите в рабочую ветку, и пользователь потерял бы сессию посреди работы.

Нужен fine-grained токен GitHub с правом Contents: Read and write на этот репозиторий,
в секретах Streamlit (.streamlit/secrets.toml или настройки приложения):

    [github]
    token = "github_pat_..."
    repo = "choodnovsky/geographija"
    branch = "data"          # необязательно
"""

from __future__ import annotations

import base64
import hashlib
import logging
from pathlib import Path

import requests

log = logging.getLogger("vrp.store")
API = "https://api.github.com"


class GitHubStore:
    def __init__(self, token: str, repo: str, branch: str = "data", timeout: float = 20):
        self.repo, self.branch, self.timeout = repo, branch, timeout
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        })
        self._uploaded: dict[str, str] = {}  # путь → хэш последней загруженной версии

    def _url(self, tail: str) -> str:
        return f"{API}/repos/{self.repo}" + (f"/{tail}" if tail else "")

    def _get(self, tail: str, **kw) -> requests.Response:
        return self.session.get(self._url(tail), timeout=self.timeout, **kw)

    def ensure_branch(self) -> None:
        """Создаёт ветку data от ветки по умолчанию, если её ещё нет."""
        r = self._get(f"git/ref/heads/{self.branch}")
        if r.status_code == 200:
            return
        if r.status_code != 404:
            r.raise_for_status()
        default = self.session.get(self._url(""), timeout=self.timeout)
        default.raise_for_status()
        base = default.json()["default_branch"]
        ref = self._get(f"git/ref/heads/{base}")
        ref.raise_for_status()
        created = self.session.post(
            self._url("git/refs"),
            json={"ref": f"refs/heads/{self.branch}", "sha": ref.json()["object"]["sha"]},
            timeout=self.timeout,
        )
        created.raise_for_status()
        log.info("Создана ветка %s от %s", self.branch, base)

    def _meta(self, path: str) -> dict | None:
        r = self._get(f"contents/{path}", params={"ref": self.branch})
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.json()

    def download(self, path: str, dest: Path) -> bool:
        """Скачивает файл из ветки в dest. False — файла в ветке ещё нет."""
        r = self._get(f"contents/{path}", params={"ref": self.branch},
                      headers={"Accept": "application/vnd.github.raw+json"})
        if r.status_code == 404:
            return False
        r.raise_for_status()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(r.content)
        self._uploaded[path] = hashlib.sha256(r.content).hexdigest()
        return True

    def upload(self, path: str, src: Path, message: str) -> bool:
        """Коммитит локальный файл в ветку, если он изменился. True — был коммит."""
        if not src.exists():
            return False
        data = src.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if self._uploaded.get(path) == digest:
            return False
        body = {
            "message": message,
            "content": base64.b64encode(data).decode(),
            "branch": self.branch,
        }
        meta = self._meta(path)
        if meta:
            body["sha"] = meta["sha"]
        r = self.session.put(self._url(f"contents/{path}"), json=body, timeout=self.timeout)
        r.raise_for_status()
        self._uploaded[path] = digest
        return True
