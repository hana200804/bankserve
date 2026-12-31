"""python -m bankserve.api.server: serve the current release, or one named release, until stopped."""

import argparse
import asyncio
import json
import re
import sys

import uvicorn

from bankserve.api.app import create_app
from bankserve.api.settings import Settings
from bankserve.contracts import Backend, Bundle, BundleError, load_bundle


def current_release(settings: Settings) -> tuple[str, str]:
    current = json.loads((settings.releases_dir / "current.json").read_text("utf-8"))
    version, sha256 = current["version"], current["bundle_sha256"]
    # load_bundle skips the comparison for None, so a null hash must not get that far.
    if not isinstance(version, str) or not isinstance(sha256, str):
        raise BundleError("current.json must name a version and its bundle_sha256")
    return version, sha256


def create_backend(bundle: Bundle, version: str, settings: Settings) -> Backend:
    if settings.backend == "triton":
        from bankserve.runtime.triton_backend import TritonBackend

        return TritonBackend(
            settings.triton_address,
            version,
            bundle.sha256,
            n_features=bundle.n_features,
            n_labels=bundle.n_labels,
        )
    from bankserve.runtime.ort_backend import OrtBackend

    return OrtBackend(
        bundle.model_path,
        version,
        settings.ort_threads,
        settings.pool_workers,
        n_features=bundle.n_features,
        n_labels=bundle.n_labels,
    )


async def serve(args: argparse.Namespace) -> None:
    try:
        settings = Settings.from_env()
        version, sha256 = (
            (args.release, args.bundle_sha256) if args.release is not None else current_release(settings)
        )
        if not re.fullmatch(r"[A-Za-z0-9_-]+", version):  # it becomes a directory name
            raise BundleError("invalid release version")
        bundle = load_bundle(settings.releases_dir / version / "bundle", expected_sha256=sha256)
        # Built inside the running loop because an async gRPC channel binds to the loop that creates it.
        app = create_app(bundle, create_backend(bundle, version, settings), settings)
    except Exception as e:
        sys.exit(f"cannot start: {type(e).__name__}: {e}")
    await uvicorn.Server(uvicorn.Config(app, host=args.host, port=args.port, access_log=False)).serve()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="bankserve.api.server", description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8088)
    parser.add_argument("--release", help="serve this version instead of releases/current.json")
    parser.add_argument("--bundle-sha256", help="expected bundle hash, required with --release")
    args = parser.parse_args(argv)
    if (args.release is None) != (args.bundle_sha256 is None):
        parser.error("--release and --bundle-sha256 go together")
    try:
        asyncio.run(serve(args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
