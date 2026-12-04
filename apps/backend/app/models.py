"""Models are downloaded only after the user agrees.

Each model file (YuNet, FER+, YOLOX) registers itself here with what the user needs to know before agreeing: what it is
for, how big it is and where it comes from. A detector that needs a file that is not in the models folder asks the
manager; without consent it raises `ModelNeeded`, which the web app turns into a window with a Download button. After
consent (`POST /api/models/<key>/download`) the file is fetched once into the models folder and kept there.

Setting TARGETCAM_ALLOW_DOWNLOADS=1 is the unattended consent: everything downloads when first needed.
"""
import logging
import os
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from . import ai

log = logging.getLogger("targetcam.models")
MIN_MODEL_BYTES = 100_000  # a small model is still more than an error page


def download_file(
    url: str,
    dest: Path,
    opener: Callable = urllib.request.urlopen,
    timeout: float = 60,
    min_bytes: int = MIN_MODEL_BYTES,
    progress: Callable[[int, int], None] | None = None,
) -> None:
    """Download `url` to `dest` (atomically). Raises RuntimeError with a hint if it does not work."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        log.warning("downloading %s", url)
        request = urllib.request.Request(url, headers={"User-Agent": "targetcam"})
        with opener(request, timeout=timeout) as response:
            log.warning("connected, %s bytes", response.headers.get("Content-Length") if hasattr(response, "headers") else "?")
            total = int(getattr(response, "headers", {}).get("Content-Length") or 0)
            done = 0
            with tmp.open("wb") as out:
                while True:
                    chunk = response.read(256 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    done += len(chunk)
                    if progress:
                        progress(done, total)
        if done < min_bytes:
            raise ValueError(f"only {done} bytes received")
        tmp.replace(dest)
        log.warning("saved %s", dest)
    except Exception as exc:
        log.error("download of %s failed: %r", url, exc)
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"could not download {dest.name} ({exc}). Download {url} and save it as {dest}"
        ) from exc


@dataclass(frozen=True)
class ModelSpec:
    key: str
    title: str
    purpose: str
    file: str
    url: str
    source: str  # the project page, where the licence is
    size_mb: float
    min_bytes: int = MIN_MODEL_BYTES
    timeout: float = 30  # seconds without data before giving up (not the whole download)


class ModelNeeded(RuntimeError):
    """A model file is missing and the user has not agreed to download it (yet)."""

    def __init__(self, spec: ModelSpec, declined: bool = False):
        self.key, self.declined = spec.key, declined
        super().__init__(
            f"{spec.title} is not downloaded ({spec.size_mb:g} MB). "
            + ("Allow the download to use it." if declined else "Waiting for your OK to download it.")
        )


class ModelManager:
    def __init__(self) -> None:
        self._specs: dict[str, ModelSpec] = {}
        self._allowed: set[str] = set()
        self._declined: set[str] = set()
        self._wanted: set[str] = set()  # asked for by a feature, waiting for an answer
        self._busy: set[str] = set()
        self._errors: dict[str, str] = {}
        self._progress: dict[str, tuple[int, int]] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()
        self.allow_all = os.environ.get("TARGETCAM_ALLOW_DOWNLOADS") == "1"

    def register(self, spec: ModelSpec) -> ModelSpec:
        self._specs[spec.key] = spec
        self._locks.setdefault(spec.key, threading.Lock())
        return spec

    def spec(self, key: str) -> ModelSpec:
        try:
            return self._specs[key]
        except KeyError:
            raise KeyError(f"unknown model {key!r}") from None

    def path(self, key: str) -> Path:
        return ai.MODELS_DIR / self.spec(key).file

    def state(self, key: str) -> str:
        """present | downloading | error | needed (a feature is waiting for an answer) | declined | absent"""
        with self._guard:
            if key in self._busy:
                return "downloading"
            if self.path(key).exists():
                return "present"
            if key in self._errors:
                return "error"
            if key in self._wanted:
                return "needed"
            if key in self._declined:
                return "declined"
            return "absent"

    def listing(self) -> list[dict]:
        return [
            {
                "key": s.key, "title": s.title, "purpose": s.purpose, "file": s.file, "url": s.url,
                "source": s.source, "size_mb": s.size_mb, "folder": str(ai.MODELS_DIR),
                "state": self.state(s.key), "error": self._errors.get(s.key),
                "downloaded_mb": round(self._progress.get(s.key, (0, 0))[0] / 1e6, 1),
                "total_mb": round(self._progress.get(s.key, (0, 0))[1] / 1e6, 1) or s.size_mb,
            }
            for s in self._specs.values()
        ]

    # -- consent --
    def allow(self, key: str) -> None:
        """The user agreed: fetch the file in the background."""
        self.spec(key)
        with self._guard:
            self._allowed.add(key)
            self._declined.discard(key)
            self._wanted.discard(key)
            self._errors.pop(key, None)
            self._busy.add(key)  # shown as downloading at once, not after the thread has started
        spec = self._specs[key]
        threading.Thread(target=self._safe_fetch, args=(spec,), name=f"download-{key}", daemon=True).start()

    def decline(self, key: str) -> None:
        self.spec(key)
        with self._guard:
            self._declined.add(key)
            self._wanted.discard(key)
            self._allowed.discard(key)

    def _safe_fetch(self, spec: ModelSpec) -> None:
        try:
            self._fetch(spec, self.path(spec.key))
        except Exception:
            pass  # recorded in _errors
        finally:
            with self._guard:
                self._busy.discard(spec.key)

    def _fetch(self, spec: ModelSpec, dest: Path) -> None:
        with self._locks[spec.key]:  # one download at a time per model, others wait for it
            if dest.exists():
                return
            with self._guard:
                self._busy.add(spec.key)
                self._progress[spec.key] = (0, 0)
            try:
                download_file(spec.url, dest, min_bytes=spec.min_bytes, timeout=spec.timeout,
                              progress=lambda done, total: self._progress.__setitem__(spec.key, (done, total)))
                with self._guard:
                    self._errors.pop(spec.key, None)
            except Exception as exc:
                with self._guard:
                    self._errors[spec.key] = str(exc)
                raise
            finally:
                with self._guard:
                    self._busy.discard(spec.key)

    def downloader(self, key: str) -> Callable[[str, Path], None]:
        """What a detector calls when its file is missing: downloads if the user agreed, else raises ModelNeeded."""

        def fetch(url: str, dest: Path) -> None:
            spec = self.spec(key)
            with self._guard:
                agreed = self.allow_all or key in self._allowed
                declined = key in self._declined
            if not agreed:
                if not declined:
                    with self._guard:
                        self._wanted.add(key)
                raise ModelNeeded(spec, declined)
            self._fetch(spec, dest)

        return fetch


models = ModelManager()
