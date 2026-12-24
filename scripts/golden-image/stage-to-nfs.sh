#!/usr/bin/env bash
# Stage finalized golden VM artifacts onto cluster NFS (<nfs-server>:/nfs/macos-ci/macos26-golden/)
# with sparse-preserving transfer, 0444 permissions, verified SHA-512 on NFS, and atomic
# move of checksums.sha512 LAST so the Spark NVMe cache DaemonSet only syncs complete sets.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: stage-to-nfs.sh --artifacts-dir <dir> --nfs-server <ip-or-host> [--nfs-export /nfs] [--subdir macos-ci/macos26-golden] [--namespace macos-image-upload]

Environment overrides: NFS_SERVER, NFS_EXPORT, NFS_SUBDIR, UPLOAD_NS
EOF
}

ARTIFACTS_DIR=""
NFS_SERVER="${NFS_SERVER:-}"
NFS_EXPORT="${NFS_EXPORT:-/nfs}"
SUBDIR="${NFS_SUBDIR:-macos-ci/macos26-golden}"
UPLOAD_NS="${UPLOAD_NS:-macos-image-upload}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --artifacts-dir) ARTIFACTS_DIR="$2"; shift 2 ;;
        --nfs-server) NFS_SERVER="$2"; shift 2 ;;
        --nfs-export) NFS_EXPORT="$2"; shift 2 ;;
        --subdir) SUBDIR="$2"; shift 2 ;;
        --namespace) UPLOAD_NS="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown arg: $1" >&2; usage >&2; exit 2 ;;
    esac
done

[[ -n "$ARTIFACTS_DIR" && -n "$NFS_SERVER" ]] || { usage >&2; exit 2; }
for f in disk.img aux.img AVPBooter.vmapple2.bin config.json checksums.sha512; do
    [[ -f "$ARTIFACTS_DIR/$f" ]] || { echo "Missing $ARTIFACTS_DIR/$f" >&2; exit 1; }
done

cleanup() {
    kubectl delete namespace "$UPLOAD_NS" --ignore-not-found --wait=false >/dev/null 2>&1 || true
}
trap cleanup EXIT

echo "Creating temporary NFS uploader pod in namespace $UPLOAD_NS..."
kubectl create namespace "$UPLOAD_NS" --dry-run=client -o yaml | kubectl apply -f -
cat <<EOF | kubectl apply -f -
apiVersion: v1
kind: Pod
metadata:
  name: nfs-uploader
  namespace: ${UPLOAD_NS}
spec:
  restartPolicy: Never
  containers:
    - name: uploader
      image: python:3.12-slim
      command: ["sleep", "3600"]
      volumeMounts:
        - name: nfs-root
          mountPath: /nfs
  volumes:
    - name: nfs-root
      nfs:
        server: ${NFS_SERVER}
        path: ${NFS_EXPORT}
EOF

kubectl -n "$UPLOAD_NS" wait --for=condition=Ready pod/nfs-uploader --timeout=120s

TARGET_DIR="/nfs/${SUBDIR}"
STAGE_DIR="/nfs/${SUBDIR}/.staging.$$"
kubectl -n "$UPLOAD_NS" exec nfs-uploader -- mkdir -p "$TARGET_DIR" "$STAGE_DIR"

# Copy small files cleanly via kubectl cp (avoids SPDY stdin EOF truncation)
for f in AVPBooter.vmapple2.bin config.json aux.img; do
    echo "Uploading $f..."
    kubectl -n "$UPLOAD_NS" cp "$ARTIFACTS_DIR/$f" "nfs-uploader:$STAGE_DIR/$f"
done

# Stream disk.img sparse-preserving + gzip-compressed over stdin:
# On sender, read 1 MiB blocks; emit only non-zero blocks with their offsets (header: <Q offset, <I len, payload),
# terminated by (0, 0) + final total file size (<Q), gzipped on the fly!
echo "Streaming sparse disk.img (zero-block skipping + gzip) to NFS..."
python3 - "$ARTIFACTS_DIR/disk.img" <<'PY' | gzip -1 | kubectl -n "$UPLOAD_NS" exec -i nfs-uploader -- python3 -c '
import gzip, os, struct, sys
dst = sys.argv[1]
stream = gzip.GzipFile(fileobj=sys.stdin.buffer, mode="rb")
def read_exact(n):
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError(f"Unexpected EOF reading {n} bytes (got {len(buf)})")
        buf.extend(chunk)
    return bytes(buf)

total_size = struct.unpack("<Q", read_exact(8))[0]
with open(dst, "wb") as f:
    f.truncate(total_size)
    written_blocks = 0
    while True:
        off, length = struct.unpack("<QI", read_exact(12))
        if length == 0:
            break
        data = read_exact(length)
        f.seek(off)
        f.write(data)
        written_blocks += 1
        if written_blocks % 2048 == 0:
            print(f"  received {written_blocks} MiB non-zero blocks...", file=sys.stderr, flush=True)
    f.flush()
    os.fsync(f.fileno())
print(f"Sparse write complete: {dst} logical={total_size} non_zero_mib={written_blocks}", file=sys.stderr, flush=True)
' "$STAGE_DIR/disk.img"
import os, struct, sys
src = sys.argv[1]
total = os.path.getsize(src)
out = sys.stdout.buffer
out.write(struct.pack("<Q", total))
BLOCK = 1024 * 1024
zero = b"\x00" * BLOCK
sent = 0
with open(src, "rb") as f:
    off = 0
    while off < total:
        buf = f.read(BLOCK)
        if not buf:
            break
        if buf != zero[:len(buf)]:
            out.write(struct.pack("<QI", off, len(buf)))
            out.write(buf)
            sent += 1
            if sent % 2048 == 0:
                print(f"  sent {sent} MiB non-zero blocks ({off / (1024**3):.1f} / {total / (1024**3):.1f} GiB)...", file=sys.stderr, flush=True)
        off += len(buf)
out.write(struct.pack("<QI", 0, 0))
out.flush()
print(f"Sender finished: {sent} MiB non-zero out of {total / (1024**3):.1f} GiB", file=sys.stderr, flush=True)
PY

echo "Uploading checksums.sha512 to staging and verifying on NFS..."
kubectl -n "$UPLOAD_NS" exec -i nfs-uploader -- sh -c "cat > '$STAGE_DIR/checksums.sha512'" < "$ARTIFACTS_DIR/checksums.sha512"

kubectl -n "$UPLOAD_NS" exec nfs-uploader -- sh -eu -c "
cd '$STAGE_DIR'
sha512sum -c checksums.sha512
chmod 0444 disk.img aux.img AVPBooter.vmapple2.bin config.json checksums.sha512
chmod 0755 '$TARGET_DIR'
rm -f '$TARGET_DIR/checksums.sha512'
mv -f disk.img '$TARGET_DIR/disk.img'
mv -f aux.img '$TARGET_DIR/aux.img'
mv -f AVPBooter.vmapple2.bin '$TARGET_DIR/AVPBooter.vmapple2.bin'
mv -f config.json '$TARGET_DIR/config.json'
# Move checksums.sha512 LAST so cache sync DaemonSet only observes complete sets
mv -f checksums.sha512 '$TARGET_DIR/checksums.sha512'
rmdir '$STAGE_DIR'
cd '$TARGET_DIR'
ls -la
du -sh disk.img aux.img AVPBooter.vmapple2.bin config.json checksums.sha512
"

echo "NFS staging verified cleanly at ${NFS_SERVER}:${NFS_EXPORT}/${SUBDIR}"
