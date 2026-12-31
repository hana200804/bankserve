"""Copy selected files out of the NVIDIA Triton image without pulling it (9.4 GB compressed).

Runs inside the Dockerfile's first stage. Layers are streamed, so no blob is ever written to disk.
"""

import hashlib
import io
import json
import re
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

REPOSITORY = "nvidia/tritonserver"
# amd64 manifest of tag 26.12-py3 (Triton 2.76.0, ONNX Runtime 1.31.1, Ubuntu 26.04).
MANIFEST = "sha256:3dc6fcf8e572033feceff4bdd7f2f1ba7b98973d34b0ccf9b2a4ca4b6de2cbb2"
# Layer digest -> files to keep, in overlay order.
LAYERS = {
    # The binaries link against these two even when no GPU is present.
    "sha256:98d1a51a5cb9f2cc3d7a941b8ce70d577327da420f846ccc53274012df4c6a79": (
        r"usr/local/cuda-13\.5/(EULA\.txt|targets/x86_64-linux/lib/lib(cudart|cupti)\.so\..*)"
    ),
    "sha256:91e8bc9b2a563295eb14f679de88bd949e8650155f169b4a9113658810d46621": (
        r"usr/(lib/x86_64-linux-gnu/libdcgm\.so\.4.*|share/doc/datacenter-gpu-manager-4-core/copyright)"
    ),
    # Triton itself, without the CUDA, TensorRT and OpenVINO providers. Layers above it add only the license.
    "sha256:5c39b8c5622fe71ce9c50582c88b5123e545c44a95e26a419b4ae45dd3bd4699": (
        r"opt/tritonserver/(LICENSE|THIRD-PARTY-NOTICES\.txt|TRITON_VERSION|bin/tritonserver|lib/libtritonserver\.so"
        r"|backends/onnxruntime/(LICENSE|libonnxruntime\.so.*|libonnxruntime_providers_shared\.so"
        r"|libtriton_onnxruntime\.so))"
    ),
    "sha256:f47d4de023c01abed58cd88d3c7e696b5b6adaa21d2e1681734da9af5b68bfc4": (
        r"opt/tritonserver/NVIDIA_Deep_Learning_Container_License\.pdf"
    ),
}


class DropTokenOnRedirect(urllib.request.HTTPRedirectHandler):
    """The blob store is another host and must not receive the registry token."""

    def redirect_request(self, *args):
        request = super().redirect_request(*args)
        request.remove_header("Authorization")
        return request


opener = urllib.request.build_opener(DropTokenOnRedirect)


def get(kind: str, digest: str, start: int = 0):
    auth = f"https://nvcr.io/proxy_auth?scope=repository:{REPOSITORY}:pull"
    with opener.open(auth, timeout=60) as r:
        token = json.load(r)["token"]
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.docker.distribution.manifest.v2+json",
    }
    if start:
        headers["Range"] = f"bytes={start}-"
    url = f"https://nvcr.io/v2/{REPOSITORY}/{kind}/{digest}"
    response = opener.open(urllib.request.Request(url, headers=headers), timeout=60)
    if start and response.status != 206:
        raise OSError("registry ignored the range request")
    return response


class Blob(io.RawIOBase):
    """Sequential blob reader that resumes after a dropped connection and hashes what it returns."""

    def __init__(self, digest: str, size: int):
        self.digest, self.size, self.offset = digest, size, 0
        self.sha256, self.response = hashlib.sha256(), None

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        for attempt in range(10):
            if self.offset == self.size:
                return 0
            try:
                self.response = self.response or get("blobs", self.digest, self.offset)
                if n := self.response.readinto(buffer):
                    self.sha256.update(buffer[:n])
                    self.offset += n
                    return n
            except OSError as e:
                print(f"resuming at {self.offset}: {type(e).__name__}", flush=True)
            self.response = None
            time.sleep(attempt)
        raise OSError(f"download failed at byte {self.offset}")


def extract(stream, keep: str, out: Path) -> int:
    """Write the members whose whole path matches `keep`. The "data" filter rejects paths outside `out`."""
    count = 0
    with tarfile.open(fileobj=stream, mode="r|gz") as tar:
        for member in tar:
            if re.fullmatch(keep, member.name.removeprefix("./")):
                tar.extract(member, out, filter="data")
                count += 1
    return count


def main(out: Path) -> None:
    with get("manifests", MANIFEST) as r:
        raw = r.read()
    if "sha256:" + hashlib.sha256(raw).hexdigest() != MANIFEST:
        sys.exit("manifest digest mismatch")
    sizes = {layer["digest"]: layer["size"] for layer in json.loads(raw)["layers"]}
    for digest, keep in LAYERS.items():
        blob = Blob(digest, sizes[digest])
        stream = io.BufferedReader(blob, 1 << 20)
        count = extract(stream, keep, out)
        while stream.read(1 << 20):  # tar stops before the end of the blob
            pass
        # A failure here fails the build stage, so unverified files never reach the image.
        if "sha256:" + blob.sha256.hexdigest() != digest:
            sys.exit(f"layer digest mismatch: {digest}")
        print(f"{digest}: {count} files, {blob.size} bytes verified", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
