#!/usr/bin/env bash
# Download the per-row results archive (results_*.csv) and unpack it at the repository root.
#
#   bash fetch_results.sh            # downloads from RESULTS_URL below
#   bash fetch_results.sh FILE       # uses an archive you already downloaded
#
# Needs curl, zstd, tar and sha256sum. About 1 GB download, 8.4 GB unpacked.
set -euo pipefail

RESULTS_URL="${RESULTS_URL:-https://zenodo.org/records/25216981/files/deterministic_mathsolver_results.tar.zst?download=1}"  # DOI 10.5281/zenodo.25216981
ARCHIVE_SHA256="eab8d019731d954e1f7fccfa67d0cd2f787aa31aad6508e5b55794d13750d780"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if [[ $# -ge 1 ]]; then
  archive="$1"
else
  [[ "$RESULTS_URL" == __* ]] && { echo "RESULTS_URL is not set yet; pass a downloaded archive instead" >&2; exit 1; }
  archive="$ROOT/deterministic_mathsolver_results.tar.zst"
  [[ -f "$archive" ]] || curl -fL --retry 3 -o "$archive" "$RESULTS_URL"
fi

if [[ "$ARCHIVE_SHA256" != __* ]]; then
  echo "$ARCHIVE_SHA256  $archive" | sha256sum -c -
fi

zstd -dcq "$archive" | tar -x -C "$ROOT"
sha256sum -c --quiet RESULTS_ARCHIVE_SHA256SUMS
echo "unpacked $(grep -c . RESULTS_ARCHIVE_SHA256SUMS) results files; checksums match"
