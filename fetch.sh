#!/usr/bin/env bash
# fetch.sh RUN_ID DEST  -> downloads the encrypted "out" artifact of a run and unpacks it into DEST
set -e
RUN=$1; DEST=$2
KF="$(dirname "$0")/../_cloud_pub_KEY.txt"
TMP=$(mktemp -d)
gh run download "$RUN" -R unmedicatedmohan25-prog/reel-render-public -n out -D "$TMP"
KEY="$(cat "$KF")" openssl enc -d -aes-256-cbc -pbkdf2 -iter 200000 -pass env:KEY -in "$TMP/out.zip.enc" -out "$TMP/out.zip"
mkdir -p "$DEST"
python -I -c "import zipfile,sys;zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$TMP/out.zip" "$DEST"
rm -rf "$TMP"
echo "unpacked into $DEST"
