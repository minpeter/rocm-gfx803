"""Pull a public OCI image from GHCR and unpack it into a rootfs without docker (layer order, OCI whiteouts).
Each blob downloads as parallel 64 MB HTTP ranges (GHCR throttles single connections), resumes after dropped
connections, and is sha256-verified.
Usage: python3 rocm/oci_pull.py [--keep-layers] <repo> <tag> <rootfs dir>
"""
import argparse
import hashlib
import json
import os
import posixpath
import shutil
import subprocess
import tarfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

SEG_WORKERS = int(os.environ.get("OCI_SEGMENT_WORKERS", "16"))
SEGMENT = 64 << 20  # GHCR throttles each connection (~1 MB/s here): big blobs download as parallel ranges
PERMANENT_HTTP_CODES = frozenset({401, 403, 404, 410})
ACC = (
    "application/vnd.oci.image.index.v1+json,application/vnd.docker.distribution.manifest.list.v2+json,"
    "application/vnd.oci.image.manifest.v1+json,application/vnd.docker.distribution.manifest.v2+json"
)


class UnsafeArchiveError(ValueError):
    """Raised when an OCI layer contains path traversal, escaping links, or unsafe whiteouts."""


def fetch_token(repo):
    url = f"https://ghcr.io/token?scope=repository:{repo}:pull"
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)["token"]


def get(repo, path, accept=ACC, start=0):
    # GHCR anonymous tokens expire within minutes and a 9 GB layer takes longer: fresh token per request.
    tok = fetch_token(repo)
    h = {"Authorization": f"Bearer {tok}", "Accept": accept}
    if start:
        h["Range"] = f"bytes={start}-"
    return urllib.request.urlopen(urllib.request.Request(f"https://ghcr.io/v2/{repo}/{path}", headers=h), timeout=60)


def fetch_range(repo, dg, path, start, end):
    """Download bytes [start, end) of blob dg into path (resumable)."""
    for attempt in range(80):
        have = os.path.getsize(path) if os.path.exists(path) else 0
        if have >= end - start:
            return
        try:
            tok = fetch_token(repo)
            h = {"Authorization": f"Bearer {tok}", "Range": f"bytes={start + have}-{end - 1}"}
            req = urllib.request.Request(f"https://ghcr.io/v2/{repo}/blobs/{dg}", headers=h)
            with urllib.request.urlopen(req, timeout=60) as r, open(path, "ab") as f:
                if r.status != 206:
                    raise IOError(f"no range support ({r.status})")
                while chunk := r.read(1 << 20):
                    f.write(chunk)
        except urllib.error.HTTPError as e:
            if e.code in PERMANENT_HTTP_CODES:
                raise SystemExit(f"HTTP {e.code} fetching {dg} [{start}, {end}): {e.reason}") from e
            time.sleep(min(30, 2 ** min(attempt, 5)))
        except Exception:  # noqa: BLE001 - dropped connections, timeouts: resume
            time.sleep(min(30, 2 ** min(attempt, 5)))
    raise SystemExit(f"gave up on {dg} [{start}, {end})")


def fetch(repo, layer, cache):
    dg, size = layer["digest"], layer["size"]
    blob = os.path.join(cache, dg.replace(":", "_"))
    if os.path.exists(blob):
        return blob
    seg_dir = blob + ".segs"
    os.makedirs(seg_dir, exist_ok=True)
    bounds = [(s, min(s + SEGMENT, size)) for s in range(0, size, SEGMENT)]
    with ThreadPoolExecutor(SEG_WORKERS) as pool:
        list(pool.map(lambda b: fetch_range(repo, dg, os.path.join(seg_dir, f"{b[0]:016d}"), *b), bounds))
    h = hashlib.sha256()
    with open(blob + ".part", "wb") as out:
        for s, _ in bounds:
            with open(os.path.join(seg_dir, f"{s:016d}"), "rb") as f:
                while chunk := f.read(1 << 24):
                    h.update(chunk)
                    out.write(chunk)
    if "sha256:" + h.hexdigest() != dg:
        shutil.rmtree(seg_dir)
        os.remove(blob + ".part")
        raise SystemExit(f"digest mismatch on {dg}, segments removed: run again")
    os.rename(blob + ".part", blob)
    shutil.rmtree(seg_dir)
    print(f"downloaded {dg[:19]} {size / 1e9:.2f} GB", flush=True)
    return blob


def detect_compression(blob_path, media_type=""):
    """Detect layer compression from magic bytes first, falling back to OCI mediaType."""
    with open(blob_path, "rb") as f:
        header = f.read(512)
    if header.startswith(b"\x28\xb5\x2f\xfd"):
        return "zstd", ["--zstd"]
    if header.startswith(b"\x1f\x8b"):
        return "gzip", ["-z"]
    if header.startswith(b"BZh"):
        return "bzip2", ["-j"]
    if header.startswith(b"\xfd7zXZ\x00"):
        return "xz", ["-J"]
    if len(header) >= 262 and header[257:262] == b"ustar":
        return "none", []

    mt = (media_type or "").lower()
    if "zstd" in mt:
        return "zstd", ["--zstd"]
    if "gzip" in mt:
        return "gzip", ["-z"]
    if "bzip2" in mt:
        return "bzip2", ["-j"]
    if "xz" in mt:
        return "xz", ["-J"]
    return "none", []


def sanitize_member_name(name):
    """Validate and normalize a tar member path; reject absolute paths, NULs, and '..' components."""
    if not name or "\x00" in name:
        raise UnsafeArchiveError(f"invalid tar member name: {name!r}")
    if name.startswith("/"):
        raise UnsafeArchiveError(f"absolute tar member path rejected: {name!r}")
    stripped = name.rstrip("/")
    if not stripped:
        raise UnsafeArchiveError(f"empty tar member path rejected: {name!r}")
    parts = stripped.split("/")
    if any(p == ".." for p in parts):
        raise UnsafeArchiveError(f"path traversal component rejected: {name!r}")
    norm = posixpath.normpath(stripped)
    if norm.startswith("/") or norm == ".." or norm.startswith("../"):
        raise UnsafeArchiveError(f"normalized path escapes root: {name!r} -> {norm!r}")
    return norm


def _is_within(path_real, root_real, strict=False):
    if strict:
        return path_real.startswith(root_real + os.sep)
    return path_real == root_real or path_real.startswith(root_real + os.sep)


def _iter_ancestors(rel):
    parts = rel.split("/")
    for i in range(1, len(parts)):
        yield "/".join(parts[:i])


def _is_whited_out(rel, whited_out_paths, whited_out_dirs):
    if "" in whited_out_dirs:
        return True
    if rel in whited_out_paths:
        return True
    for anc in _iter_ancestors(rel):
        if anc in whited_out_paths or anc in whited_out_dirs:
            return True
    return False


def _validate_relative_symlink(rel, linkname, raw_name):
    parent = posixpath.dirname(rel)
    stack = [p for p in parent.split("/") if p and p != "."]
    for part in linkname.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            if not stack:
                raise UnsafeArchiveError(f"relative symlink escapes root: {raw_name!r} -> {linkname!r}")
            stack.pop()
        else:
            stack.append(part)


def _read_tar_entries(blob_path, kind):
    """Stream tar member metadata once: (raw_name, type_char, linkname)."""
    entries = []

    def collect(tf):
        for member in tf:
            if member.issym():
                t = "s"
            elif member.islnk():
                t = "l"
            elif member.isdir():
                t = "d"
            else:
                t = "f"
            entries.append((member.name, t, member.linkname))

    if kind == "zstd":
        proc = subprocess.Popen(["zstd", "-dc", blob_path], stdout=subprocess.PIPE)
        try:
            with tarfile.open(fileobj=proc.stdout, mode="r|") as tf:
                collect(tf)
        finally:
            if proc.stdout is not None:
                proc.stdout.close()
            rc = proc.wait()
        if rc != 0:
            raise subprocess.CalledProcessError(rc, ["zstd", "-dc", blob_path])
    else:
        mode = {"gzip": "r|gz", "bzip2": "r|bz2", "xz": "r|xz", "none": "r|"}[kind]
        with tarfile.open(blob_path, mode=mode) as tf:
            collect(tf)
    return entries


def _check_ancestors(rel, root, root_real, layer_unsafe_links, whited_out_paths, whited_out_dirs, raw_name):
    for anc in _iter_ancestors(rel):
        if anc in layer_unsafe_links:
            raise UnsafeArchiveError(f"path traverses unsafe symlink in layer: {raw_name!r} via {anc!r}")
        if _is_whited_out(anc, whited_out_paths, whited_out_dirs):
            continue
        p = os.path.join(root, anc)
        if os.path.lexists(p):
            p_real = os.path.realpath(p)
            if not _is_within(p_real, root_real, strict=False):
                raise UnsafeArchiveError(f"path traverses symlink escaping root: {raw_name!r} via {anc!r} -> {p_real!r}")
    parent_rel = posixpath.dirname(rel)
    if parent_rel and not _is_whited_out(parent_rel, whited_out_paths, whited_out_dirs):
        parent_real = os.path.realpath(os.path.join(root, parent_rel))
        if not _is_within(parent_real, root_real, strict=False):
            raise UnsafeArchiveError(f"parent directory escapes root: {raw_name!r} -> {parent_real!r}")


def validate_and_collect_whiteouts(blob_path, kind, root):
    """Validate all tar members before applying whiteouts or extracting.

    Returns a list of (whiteout_kind, rel_path) actions to apply prior to tar extraction.
    """
    root_real = os.path.realpath(root)
    entries = _read_tar_entries(blob_path, kind)

    sanitized = []
    whiteouts = []
    whited_out_paths = set()
    whited_out_dirs = set()

    # Pass 1: sanitize every member name and validate whiteout markers against current rootfs state.
    for raw_name, mtype, linkname in entries:
        rel = sanitize_member_name(raw_name)
        if rel == ".":
            if mtype != "d":
                raise UnsafeArchiveError(f"non-directory root entry rejected: {raw_name!r}")
            continue

        base = posixpath.basename(rel)
        if base == ".wh..wh..opq":
            _check_ancestors(rel, root, root_real, set(), set(), set(), raw_name)
            dir_rel = posixpath.dirname(rel)
            if dir_rel:
                d_path = os.path.join(root, dir_rel)
                if os.path.islink(d_path):
                    raise UnsafeArchiveError(f"opaque whiteout target is a symlink: {raw_name!r}")
                if os.path.lexists(d_path) and not _is_within(os.path.realpath(d_path), root_real, strict=False):
                    raise UnsafeArchiveError(f"opaque whiteout directory escapes root: {raw_name!r}")
            whiteouts.append(("opaque", dir_rel))
            whited_out_dirs.add(dir_rel)
        elif base.startswith(".wh."):
            _check_ancestors(rel, root, root_real, set(), set(), set(), raw_name)
            target_name = base[4:]
            if not target_name or target_name in (".", "..") or "/" in target_name or "\x00" in target_name:
                raise UnsafeArchiveError(f"invalid whiteout target name: {raw_name!r}")
            parent_rel = posixpath.dirname(rel)
            target_rel = posixpath.join(parent_rel, target_name) if parent_rel else target_name
            target_path = os.path.join(root, target_rel)
            parent_real = os.path.realpath(os.path.dirname(target_path))
            if not _is_within(parent_real, root_real, strict=False):
                raise UnsafeArchiveError(f"whiteout parent escapes root: {raw_name!r} -> {parent_real!r}")
            if os.path.lexists(target_path) and not os.path.islink(target_path):
                target_real = os.path.realpath(target_path)
                if not _is_within(target_real, root_real, strict=True):
                    raise UnsafeArchiveError(f"whiteout target escapes root: {raw_name!r} -> {target_real!r}")
            whiteouts.append(("delete", target_rel))
            whited_out_paths.add(target_rel)
        else:
            sanitized.append((raw_name, rel, mtype, linkname))

    # Pass 2: validate all extracted members (paths, hardlinks, symlinks, and intra-layer link chains).
    layer_unsafe_links = set()
    for raw_name, rel, mtype, linkname in sanitized:
        _check_ancestors(rel, root, root_real, layer_unsafe_links, whited_out_paths, whited_out_dirs, raw_name)

        if rel in layer_unsafe_links:
            raise UnsafeArchiveError(f"entry overwrites/traverses unsafe symlink in same layer: {raw_name!r}")

        target_path = os.path.join(root, rel)
        if mtype == "l":
            link_rel = sanitize_member_name(linkname)
            if link_rel == ".":
                raise UnsafeArchiveError(f"hardlink to root rejected: {raw_name!r} -> {linkname!r}")
            _check_ancestors(link_rel, root, root_real, layer_unsafe_links, whited_out_paths, whited_out_dirs, linkname)
            if link_rel in layer_unsafe_links:
                raise UnsafeArchiveError(f"hardlink to unsafe symlink rejected: {raw_name!r} -> {linkname!r}")
            link_path = os.path.join(root, link_rel)
            if not _is_whited_out(link_rel, whited_out_paths, whited_out_dirs) and os.path.lexists(link_path):
                if not _is_within(os.path.realpath(link_path), root_real, strict=True):
                    raise UnsafeArchiveError(f"hardlink target escapes root: {raw_name!r} -> {linkname!r}")
        elif mtype == "s":
            if "\x00" in linkname:
                raise UnsafeArchiveError(f"invalid symlink target: {raw_name!r} -> {linkname!r}")
            if linkname.startswith("/"):
                if ".." in linkname.split("/"):
                    raise UnsafeArchiveError(f"absolute symlink with '..' rejected: {raw_name!r} -> {linkname!r}")
                # Chroot-absolute symlinks (e.g. /etc/alternatives/* -> /usr/bin/*) are valid inside a rootfs,
                # but resolve outside root on the host; forbid any member from traversing through them.
                layer_unsafe_links.add(rel)
            else:
                _validate_relative_symlink(rel, linkname, raw_name)
                resolved = os.path.realpath(os.path.join(os.path.dirname(target_path), linkname))
                if not _is_within(resolved, root_real, strict=False):
                    layer_unsafe_links.add(rel)
        elif mtype == "d":
            if not _is_whited_out(rel, whited_out_paths, whited_out_dirs) and os.path.islink(target_path):
                if not _is_within(os.path.realpath(target_path), root_real, strict=False):
                    raise UnsafeArchiveError(f"directory entry traverses escaping symlink: {raw_name!r}")

    return whiteouts


def apply_whiteouts(whiteouts, root):
    """Apply validated OCI whiteouts inside root with defense-in-depth realpath containment checks."""
    root_real = os.path.realpath(root)
    for kind, rel in whiteouts:
        if kind == "opaque":
            d = os.path.join(root, rel) if rel else root
            if os.path.islink(d):
                raise UnsafeArchiveError(f"opaque whiteout target is a symlink: {d!r}")
            if not os.path.isdir(d):
                continue
            d_real = os.path.realpath(d)
            if not _is_within(d_real, root_real, strict=False):
                raise UnsafeArchiveError(f"opaque whiteout directory escapes root: {d!r} -> {d_real!r}")
            for entry in os.listdir(d):
                p = os.path.join(d, entry)
                if not os.path.islink(p):
                    p_real = os.path.realpath(p)
                    if not _is_within(p_real, root_real, strict=True):
                        raise UnsafeArchiveError(f"opaque whiteout child escapes root: {p!r} -> {p_real!r}")
                if os.path.isdir(p) and not os.path.islink(p):
                    shutil.rmtree(p)
                else:
                    os.remove(p)
        elif kind == "delete":
            p = os.path.join(root, rel)
            parent_real = os.path.realpath(os.path.dirname(p))
            if not _is_within(parent_real, root_real, strict=False):
                raise UnsafeArchiveError(f"whiteout parent escapes root: {p!r} -> {parent_real!r}")
            if not os.path.lexists(p):
                continue
            if not os.path.islink(p):
                p_real = os.path.realpath(p)
                if not _is_within(p_real, root_real, strict=True):
                    raise UnsafeArchiveError(f"whiteout target escapes root: {p!r} -> {p_real!r}")
            if os.path.isdir(p) and not os.path.islink(p):
                shutil.rmtree(p)
            else:
                os.remove(p)


def extract_layer(blob_path, root, media_type=""):
    """Validate, apply OCI whiteouts, and extract a single layer blob into root."""
    kind, tar_flags = detect_compression(blob_path, media_type)
    whiteouts = validate_and_collect_whiteouts(blob_path, kind, root)
    apply_whiteouts(whiteouts, root)
    subprocess.run(
        [
            "tar",
            *tar_flags,
            "-xf",
            blob_path,
            "-C",
            root,
            "--exclude=*/.wh.*",
            "--exclude=.wh.*",
            "--no-same-owner",
            "--delay-directory-restore",
        ],
        check=True,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Pull a public OCI image from GHCR and unpack it into a rootfs without Docker."
    )
    parser.add_argument("repo", help="GHCR repository (e.g. schaka/rocm-migraphx-ort-torch-builder)")
    parser.add_argument("tag", help="Image tag or digest (e.g. latest-gfx803 or sha256:...)")
    parser.add_argument("root", help="Destination rootfs directory")
    parser.add_argument(
        "--keep-layers",
        action="store_true",
        help="Keep temporary <root>.layers blob cache after extraction (default: remove automatically)",
    )
    args = parser.parse_args(argv)

    repo, tag, root = args.repo, args.tag, args.root
    with get(repo, f"manifests/{tag}") as r:
        m = json.load(r)
    if "manifests" in m:
        d = next(x for x in m["manifests"] if x.get("platform", {}).get("architecture") == "amd64")["digest"]
        with get(repo, f"manifests/{d}") as r:
            m = json.load(r)
    os.makedirs(root, exist_ok=True)
    cache = root.rstrip("/") + ".layers"
    os.makedirs(cache, exist_ok=True)
    blobs = [fetch(repo, layer, cache) for layer in sorted(m["layers"], key=lambda l: -l["size"])]
    by_digest = {os.path.basename(b): b for b in blobs}
    for i, layer in enumerate(m["layers"]):
        blob = by_digest[layer["digest"].replace(":", "_")]
        extract_layer(blob, root, layer.get("mediaType", ""))
        print(f"layer {i + 1}/{len(m['layers'])} {layer['size'] / 1e9:.2f} GB extracted", flush=True)
    if not args.keep_layers:
        shutil.rmtree(cache)
        print("removed layer cache:", cache, flush=True)
    print("rootfs ready:", root)


if __name__ == "__main__":
    main()
