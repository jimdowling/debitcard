#!/usr/bin/env bash
#
# create-okr-dashboards.sh
# Run the three OKR-dashboard programs in order:
#   1. tag_feature_groups.py    register tag schemas + tag the feature groups
#   2. build_okr_meta_fgs.py    copy Hopsworks MySQL metadata -> okr_* feature groups
#   3. build_okr_dashboards.py  build the Superset Trino datasets, charts & dashboard
#
# Usage:
#   export HOPSWORKS_MYSQL_PASSWORD=...        # required (do NOT hard-code in source)
#   ./create-okr-dashboards.sh
#
# Optional env vars:
#   PYTHON                  python interpreter (default: /srv/hops/venv/bin/python3)
#   HOPSWORKS_MYSQL_HOST    default: mysql.service.consul
#   HOPSWORKS_MYSQL_USER    default: hopsworksroot
#   HOPSWORKS_MYSQL_DATABASE default: hopsworks
#
# NOTE: step 1 registers global tag schemas, which requires the Hopsworks
# platform-administrator role (HOPS_ADMIN). See README.md.

set -euo pipefail

# Always run from the directory this script lives in.
cd "$(dirname "$0")"

PYTHON="${PYTHON:-/srv/hops/venv/bin/python3}"

if [[ -z "${HOPSWORKS_MYSQL_PASSWORD:-}" ]]; then
    echo "ERROR: HOPSWORKS_MYSQL_PASSWORD is not set." >&2
    echo "       export HOPSWORKS_MYSQL_PASSWORD=... before running this script." >&2
    exit 1
fi

if [[ ! -x "$PYTHON" ]]; then
    echo "ERROR: python interpreter not found/executable: $PYTHON" >&2
    echo "       set PYTHON=/path/to/python3 to override." >&2
    exit 1
fi

run_step() {
    local n="$1" script="$2"
    echo
    echo "==================================================================="
    echo " Step ${n}: ${script}"
    echo "==================================================================="
    "$PYTHON" "$script"
}

run_step 1 tag_feature_groups.py
run_step 2 build_okr_meta_fgs.py
run_step 3 build_okr_dashboards.py

echo
echo "All steps completed. The dashboard URL is printed above (step 3)."
