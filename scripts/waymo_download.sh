#!/usr/bin/env bash
# Downloads N segments of the Waymo Open Dataset (perception, v2.0.1, Parquet) for cogndn_eval.waymo_eval.
# Needs: a Google account registered at https://waymo.com/open/licensing/ (non-commercial licence accepted)
#        and gsutil (Google Cloud SDK) logged in with that account:  gcloud auth login
# Only the two components used are fetched: camera_image (~1 GB per segment) and camera_box (small).
#
#   scripts/waymo_download.sh [N=20] [split=validation] [dest=~/waymo]
set -euo pipefail
N=${1:-20}
SPLIT=${2:-validation}
DEST=${3:-$HOME/waymo}
BUCKET=gs://waymo_open_dataset_v_2_0_1/$SPLIT
mkdir -p "$DEST/camera_image" "$DEST/camera_box"
mapfile -t SEGS < <(gsutil ls "$BUCKET/camera_box/" | grep "\.parquet$" | sed 's#.*/##; s#\.parquet$##' | head -n "$N")
echo "downloading ${#SEGS[@]} segments of $SPLIT to $DEST"
for s in "${SEGS[@]}"; do
  for c in camera_box camera_image; do
    [ -f "$DEST/$c/$s.parquet" ] || gsutil -q cp "$BUCKET/$c/$s.parquet" "$DEST/$c/"
  done
  echo "  $s"
done
du -sh "$DEST"
