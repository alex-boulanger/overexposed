#!/bin/bash
set -euo pipefail

studio=$(cd "$(dirname "$0")/.." && pwd)
repo=$(dirname "$studio")
work="$studio/package-work"
resources="$studio/src-tauri/resources"
ffmpeg_version=9.1
ffmpeg_sha=1a4d394ae63d190a526cd052eb4415c156b5c5e2df37efab41a7de0b8fde2433
x264_commit=b35605ace3ddf7c1a5d67a2eb553f034aef41d55
threads=$(sysctl -n hw.logicalcpu)
export MACOSX_DEPLOYMENT_TARGET=15.0

if [[ $(uname -s) != Darwin || $(uname -m) != arm64 ]]; then
    echo "Build the Studio bundle on an Apple Silicon Mac." >&2
    exit 1
fi

mkdir -p "$work" "$resources/ffmpeg" "$resources/notices"
uv venv --allow-existing --python 3.12 "$work/venv"
uv pip sync --python "$work/venv/bin/python" --require-hashes "$studio/scripts/worker-requirements.txt"

sign=()
if [[ -n ${APPLE_SIGNING_IDENTITY:-} && $APPLE_SIGNING_IDENTITY != "-" ]]; then
    sign=(--codesign-identity "$APPLE_SIGNING_IDENTITY")
fi
"$work/venv/bin/python" -m PyInstaller --noconfirm --clean --onedir --name overexposed-worker \
    --add-data "$repo/src/overexposed_studio/node_catalog.json:overexposed_studio" \
    --paths "$repo/src" --distpath "$work/dist" --workpath "$work/build" --specpath "$work" \
    ${sign[@]+"${sign[@]}"} "$repo/src/overexposed_studio/worker.py"
rm -rf "$resources/worker"
ditto "$work/dist/overexposed-worker" "$resources/worker"

archive="$work/ffmpeg-$ffmpeg_version.tar.xz"
if [[ ! -f $archive ]]; then
    curl -fL --retry 2 "https://ffmpeg.org/releases/ffmpeg-$ffmpeg_version.tar.xz" -o "$archive.part"
    mv "$archive.part" "$archive"
fi
printf '%s  %s\n' "$ffmpeg_sha" "$archive" | shasum -a 256 -c -
if [[ ! -d $work/ffmpeg-$ffmpeg_version ]]; then
    tar -xf "$archive" -C "$work"
fi

x264="$work/x264"
if [[ ! -d $x264/.git ]]; then
    git init -q "$x264"
fi
if ! git -C "$x264" cat-file -e "$x264_commit^{commit}" 2>/dev/null; then
    git -C "$x264" fetch --depth 1 https://github.com/mirror/x264.git "$x264_commit"
fi
git -C "$x264" checkout --quiet --detach "$x264_commit"
(
    cd "$x264"
    ./configure --prefix="$work/x264-install" --enable-static --enable-pic --disable-cli
    make -j "$threads"
    make install
)
(
    cd "$work/ffmpeg-$ffmpeg_version"
    PKG_CONFIG_PATH="$work/x264-install/lib/pkgconfig" ./configure \
        --prefix="$work/ffmpeg-install" --disable-autodetect --enable-gpl --enable-libx264 \
        --disable-doc --disable-ffplay --disable-debug --disable-network --disable-shared --enable-static
    make -j "$threads"
    install -m 755 ffmpeg ffprobe "$resources/ffmpeg/"
)

# Preserve the exact corresponding source and the build recipe for FFmpeg and x264.
cp "$archive" "$resources/notices/"
git -C "$x264" archive --format=tar.gz --prefix=x264/ "$x264_commit" > "$resources/notices/x264-$x264_commit.tar.gz"
cp "$work/ffmpeg-$ffmpeg_version/COPYING.GPLv2" "$resources/notices/FFmpeg-COPYING"
cp "$x264/COPYING" "$resources/notices/x264-COPYING"
cp "$studio/scripts/bundle-worker.sh" "$studio/scripts/worker-requirements.txt" "$resources/notices/"
"$work/venv/bin/python" - "$resources/notices" <<'PY'
from importlib.metadata import distributions
from pathlib import Path
import shutil
import sys

output = Path(sys.argv[1])
for dist in distributions():
    for path in dist.files or []:
        if not any(part.lower().startswith(("license", "copying", "notice")) for part in path.parts[1:]):
            continue
        if not any(part.endswith(".dist-info") for part in path.parts):
            continue
        if not dist.locate_file(path).is_file():
            continue
        target = output / dist.metadata["Name"] / Path(*path.parts[1:])
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(dist.locate_file(path), target)
PY
# Release signing covers the worker's nested binaries and these standalone media tools.
if [[ -n ${APPLE_SIGNING_IDENTITY:-} && $APPLE_SIGNING_IDENTITY != "-" ]]; then
    codesign --force --options runtime --timestamp --sign "$APPLE_SIGNING_IDENTITY" "$resources/ffmpeg/ffmpeg"
    codesign --force --options runtime --timestamp --sign "$APPLE_SIGNING_IDENTITY" "$resources/ffmpeg/ffprobe"
fi
