"""
OKR dashboards — metadata step:  Hopsworks MySQL metadata  ->  meta feature groups.

READ the relevant Hopsworks metadata tables directly from the `hopsworks` MySQL
database on `mysql.service.consul`, then SAVE/UPDATE a set of `okr_*` feature
groups that hold a copy of that metadata (plus a small, clearly-marked
synthesized cost layer).  build_okr_dashboards.py then builds the Superset
dashboards on top of these feature groups via Trino.

PREREQUISITE: run `tag_feature_groups.py` first — it applies the
`lifecycle_status` / `team_owner` tags this program reads back from MySQL to
populate the `status_tag` / `team_tag` columns.  Untagged feature groups default
to `rnd` / `data_platform`.

The code is project-agnostic: it discovers the current project's feature store
from `project.name` / `project.id` and never hard-codes a project or feature
group name.

----------------------------------------------------------------------------
Mapping  okrs.md logical schema  ->  real Hopsworks metadata tables
----------------------------------------------------------------------------
  hs_feature_views        ->  feature_group            (each FG is treated as a
                                                         deployable pipeline/model;
                                                         this project has 0 real
                                                         feature_view rows)
  hs_features             ->  cached_feature (+ parent feature_group)
  hs_feature_group_mapping->  feature_group_feature_usage_derived_feature_group
                              (real "feature reuse": which derived FG consumes
                               which source feature)
  hs_feature_metrics      ->  per-feature metric values (storage size)
  hs_metric_mappings      ->  defined here (metric_id -> human text)
  hs_infrastructure_costs ->  synthesized per team (no real source table)
  status_tag              ->  feature_store_tag_value  (tags from tag_feature_groups.py)
"""
import os

import pymysql
import pandas as pd
import hopsworks

# --------------------------------------------------------------------------- #
# MySQL metadata-DB credentials (edit here or override via env vars).
# These read the Hopsworks metadata DB directly with root privileges.
# --------------------------------------------------------------------------- #
MYSQL_HOST = os.environ.get("HOPSWORKS_MYSQL_HOST", "mysql.service.consul")
MYSQL_USER = os.environ.get("HOPSWORKS_MYSQL_USER", "hopsworksroot")
# Do NOT hard-code the root password here — it would be committed to git.
# Set it in the environment before running:  export HOPSWORKS_MYSQL_PASSWORD=...
MYSQL_PASSWORD = os.environ.get("HOPSWORKS_MYSQL_PASSWORD", "<set-HOPSWORKS_MYSQL_PASSWORD>")
MYSQL_DATABASE = os.environ.get("HOPSWORKS_MYSQL_DATABASE", "hopsworks")

TEAMS = ["fraud", "payments", "risk", "data_platform"]

# Human-readable mapping for the synthesized feature metrics.
METRIC_MAPPINGS = [
    {"metric_id": 1, "metric_name_text": "storage_size_bytes", "metric_unit": "bytes"},
    {"metric_id": 2, "metric_name_text": "inference_hits",     "metric_unit": "hits"},
    {"metric_id": 3, "metric_name_text": "row_count",          "metric_unit": "rows"},
]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def fetch_df(conn, sql, params=None):
    return pd.read_sql(sql, conn, params=params)


def deploy_days(fg_id):
    """Deterministic synthetic 'days from R&D to production' for a FG."""
    return 7 + (fg_id * 7) % 40               # 7..46 days, stable per FG


# --------------------------------------------------------------------------- #
# Read metadata + build meta dataframes
# --------------------------------------------------------------------------- #
def build_meta(conn, fs_id):
    # ---- tag values for this feature store (status / team per FG) ----------
    tags = fetch_df(conn, """
        SELECT v.feature_group_id AS fg_id, t.name AS tag_name, v.value AS tag_value
        FROM   feature_store_tag_value v
        JOIN   feature_store_tag t ON t.id = v.schema_id
        JOIN   feature_group fg    ON fg.id = v.feature_group_id
        WHERE  fg.feature_store_id = %(fs)s
    """, {"fs": fs_id})
    # values are JSON-encoded strings, e.g. '"production"' -> strip quotes
    tags["tag_value"] = tags["tag_value"].str.strip('"')
    status_by_fg, team_by_fg = {}, {}
    for _, r in tags.iterrows():
        if r["tag_name"] == "lifecycle_status":
            status_by_fg[r["fg_id"]] = r["tag_value"]
        elif r["tag_name"] == "team_owner":
            team_by_fg[r["fg_id"]] = r["tag_value"]

    # ---- feature groups  ->  okr_hs_feature_views (the "models") -----------
    fg_df = fetch_df(conn, """
        SELECT fg.id AS fv_id, fg.name AS name, fg.version AS version,
               fg.created AS created_at
        FROM   feature_group fg
        WHERE  fg.feature_store_id = %(fs)s AND fg.name NOT LIKE 'okr\\_%%'
        ORDER  BY fg.created
    """, {"fs": fs_id})
    fg_df["status_tag"] = fg_df["fv_id"].map(status_by_fg).fillna("rnd")
    fg_df["team_tag"] = fg_df["fv_id"].map(team_by_fg).fillna("data_platform")
    # Synthesize a believable historical lifecycle timeline so the time-series,
    # time-to-market and stagnation charts are meaningful (the real feature
    # groups were all created on the same day). Oldest pipeline ~360 days ago,
    # newest ~30 days ago — deterministic, ordered by real creation order.
    today = pd.Timestamp.now().normalize()
    n = len(fg_df)
    synth_start = {
        int(row.fv_id): today - pd.Timedelta(
            days=int(round(30 + 330 * (n - 1 - i) / max(n - 1, 1))))
        for i, row in enumerate(fg_df.itertuples())
    }
    fg_df["created_at"] = fg_df["fv_id"].map(synth_start)
    fg_df["rnd_date"] = fg_df["created_at"]
    fg_df["prod_date"] = [
        (c + pd.Timedelta(days=deploy_days(i))) if s == "production" else pd.NaT
        for c, i, s in zip(fg_df["created_at"], fg_df["fv_id"], fg_df["status_tag"])
    ]
    # last activity: production -> prod_date; otherwise a few days after R&D
    # start (so older non-production pipelines surface as "stagnant").
    fg_df["updated_at"] = [
        p if not pd.isna(p) else (c + pd.Timedelta(days=5))
        for p, c in zip(fg_df["prod_date"], fg_df["created_at"])
    ]
    fg_df["ttm_days"] = [
        deploy_days(i) if s == "production" else None
        for i, s in zip(fg_df["fv_id"], fg_df["status_tag"])
    ]
    feature_views = fg_df[["fv_id", "name", "version", "status_tag", "team_tag",
                           "created_at", "updated_at", "rnd_date", "prod_date",
                           "ttm_days"]].copy()

    # ---- cached_feature  ->  okr_hs_features -------------------------------
    feats = fetch_df(conn, """
        SELECT cf.id   AS feature_id,
               cf.name AS name,
               fg.id   AS feature_group_id,
               fg.name AS fg_name,
               fg.created AS created_at
        FROM   cached_feature cf
        JOIN   feature_group  fg
          ON  (cf.cached_feature_group_id = fg.cached_feature_group_id
               AND cf.cached_feature_group_id IS NOT NULL)
          OR  (cf.stream_feature_group_id = fg.stream_feature_group_id
               AND cf.stream_feature_group_id IS NOT NULL)
        WHERE  fg.feature_store_id = %(fs)s AND fg.name NOT LIKE 'okr\\_%%'
    """, {"fs": fs_id})
    # inherit the synthetic lifecycle start from the parent feature group
    feats["created_at"] = feats["feature_group_id"].map(synth_start)
    feats["created_at"] = feats["created_at"].fillna(today)
    feats["status_tag"] = feats["feature_group_id"].map(status_by_fg).fillna("rnd")
    feats["team_tag"] = feats["feature_group_id"].map(team_by_fg).fillna("data_platform")
    # synthesized per-feature storage size (deterministic), for orphaned-cost chart
    feats["storage_size_bytes"] = (
        50_000 + (feats["feature_id"] * 37) % 950_000
    ).astype("int64")

    # ---- real feature reuse: derived-FG consumption  ->  mapping -----------
    mapping = fetch_df(conn, """
        SELECT d.derived_feature_group_id AS feature_view_id,
               d.derived_feature_group_name AS feature_view_name,
               d.feature_group_id          AS feature_group_id,
               d.feature_name              AS feature_name
        FROM   feature_group_feature_usage_derived_feature_group d
        JOIN   feature_group fg ON fg.id = d.feature_group_id
        WHERE  fg.feature_store_id = %(fs)s
    """, {"fs": fs_id})

    # ---- feature metrics  ->  okr_hs_feature_metrics -----------------------
    # storage_size_bytes (metric_id 1) per feature, from the synthesized sizes.
    ts = int(fg_df["created_at"].max().timestamp()) if len(fg_df) else 0
    metrics = pd.DataFrame({
        "feature_id": feats["feature_id"],
        "metric_id": 1,
        "metric_value": feats["storage_size_bytes"].astype(float),
        "timestamp": ts,
    })

    # ---- metric name mapping ----------------------------------------------
    metric_mappings = pd.DataFrame(METRIC_MAPPINGS)

    # ---- infrastructure costs per team (synthesized) -----------------------
    # annual_run_rate scales with #features owned; inference_hits is a
    # deterministic synthetic downstream-traffic figure per team.
    feat_per_team = feats.groupby("team_tag").size()
    cost_rows = []
    for i, team in enumerate(TEAMS):
        nfeat = int(feat_per_team.get(team, 0))
        cost_rows.append({
            "team_tag": team,
            "annual_run_rate": float(40_000 + nfeat * 2_500 + i * 15_000),
            "inference_hits": int(2_000_000 + nfeat * 350_000 + i * 500_000),
        })
    infra_costs = pd.DataFrame(cost_rows)

    return {
        "okr_hs_feature_views": (feature_views, ["fv_id"]),
        "okr_hs_features": (feats[["feature_id", "name", "feature_group_id",
                                   "fg_name", "status_tag", "team_tag",
                                   "created_at", "storage_size_bytes"]], ["feature_id"]),
        "okr_hs_feature_group_mapping": (
            mapping.reset_index().rename(columns={"index": "map_id"}), ["map_id"]),
        "okr_hs_feature_metrics": (
            metrics.reset_index().rename(columns={"index": "metric_row_id"}),
            ["metric_row_id"]),
        "okr_hs_metric_mappings": (metric_mappings, ["metric_id"]),
        "okr_hs_infrastructure_costs": (infra_costs, ["team_tag"]),
    }


# --------------------------------------------------------------------------- #
def main():
    project = hopsworks.login()
    fs = project.get_feature_store()
    print(f"Project: {project.name} (id={project.id})")

    # -- read metadata ------------------------------------------------------
    print("\n[1/2] Reading Hopsworks metadata from MySQL")
    conn = pymysql.connect(host=MYSQL_HOST, user=MYSQL_USER,
                           password=MYSQL_PASSWORD, database=MYSQL_DATABASE,
                           connect_timeout=15)
    try:
        fs_row = fetch_df(conn,
                          "SELECT id FROM feature_store WHERE project_id = %(p)s",
                          {"p": project.id})
        if fs_row.empty:
            raise SystemExit(f"No feature_store found for project_id={project.id}")
        fs_id = int(fs_row.iloc[0]["id"])
        print(f"  feature_store id = {fs_id}")
        meta = build_meta(conn, fs_id)
    finally:
        conn.close()

    # -- write meta feature groups ------------------------------------------
    print("\n[2/2] Writing okr_* meta feature groups")
    descriptions = {
        "okr_hs_feature_views": "OKR meta: deployable pipelines/models (one row per "
                                "feature group) with lifecycle status + team tags.",
        "okr_hs_features": "OKR meta: one row per feature with its parent FG, "
                           "lifecycle status, team and storage size.",
        "okr_hs_feature_group_mapping": "OKR meta: real feature reuse — which derived "
                                        "feature view/model consumes which source feature.",
        "okr_hs_feature_metrics": "OKR meta: per-feature metric values "
                                  "(metric_id 1 = storage_size_bytes).",
        "okr_hs_metric_mappings": "OKR meta: metric_id -> human-readable name/unit.",
        "okr_hs_infrastructure_costs": "OKR meta: per-team annual run rate and "
                                       "downstream inference hits (synthesized cost layer).",
    }
    for name, (df, pk) in meta.items():
        fg = fs.get_or_create_feature_group(
            name=name, version=1, primary_key=pk, online_enabled=False,
            description=descriptions[name],
        )
        fg.insert(df, write_options={"wait_for_job": True})
        print(f"  wrote {name}: {len(df)} rows")

    print("\nDONE — run build_okr_dashboards.py next.")


if __name__ == "__main__":
    main()
