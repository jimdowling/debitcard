"""
Extract feature-store *metadata* from the Hopsworks MySQL DB and materialise it
as small Hopsworks feature groups (Delta) so Superset can chart them via Trino.

Produces three feature groups:
  - fs_meta_fg_created    : one row per feature group  (cumulative-count over time)
  - fs_meta_td_created    : one row per training dataset (cumulative-count over time)
  - fs_meta_feature_usage : one row per FG feature, with #feature-views it appears in
                            (drives both the "usage" bar and the "unused features" list)
"""
import os

import pymysql
import pandas as pd
import hopsworks

MYSQL_PASSWORD = os.environ.get("HOPSWORKS_MYSQL_PASSWORD")
if not MYSQL_PASSWORD:
    raise RuntimeError("Set HOPSWORKS_MYSQL_PASSWORD before running this script")
MYSQL = dict(host="mysql.service.consul", user="hopsworksroot",
             password=MYSQL_PASSWORD, database="hopsworks")
META_PREFIX = "fs_meta_"   # exclude our own meta FGs so the dashboard stays clean


def fetch_df(conn, sql):
    return pd.read_sql(sql, conn)


def main():
    conn = pymysql.connect(**MYSQL)

    # ---- 1. Feature groups created over time -------------------------------
    fg_df = fetch_df(conn, f"""
        SELECT fg.id           AS fg_id,
               fg.name         AS fg_name,
               fg.version      AS version,
               fg.created      AS created,
               fs.name         AS feature_store
        FROM   feature_group fg
        JOIN   feature_store fs ON fs.id = fg.feature_store_id
        WHERE  fg.name NOT LIKE '{META_PREFIX}%'
        ORDER  BY fg.created
    """)
    fg_df["created"] = pd.to_datetime(fg_df["created"])
    fg_df["cum_count"] = range(1, len(fg_df) + 1)
    fg_df["cnt"] = 1
    print(f"feature groups: {len(fg_df)}")

    # ---- 2. Training datasets created over time ----------------------------
    td_df = fetch_df(conn, """
        SELECT td.id        AS td_id,
               td.name      AS td_name,
               td.version   AS version,
               td.created   AS created
        FROM   training_dataset td
        ORDER  BY td.created
    """)
    td_df["created"] = pd.to_datetime(td_df["created"])
    td_df["cum_count"] = range(1, len(td_df) + 1)
    td_df["cnt"] = 1
    print(f"training datasets: {len(td_df)}")

    # ---- 3. Feature usage (per feature: #feature-views it appears in) ------
    # All features belonging to (cached/stream) feature groups.
    all_feats = fetch_df(conn, f"""
        SELECT fg.id   AS fg_id,
               fg.name AS fg_name,
               cf.name AS feature_name
        FROM   cached_feature cf
        JOIN   feature_group  fg
          ON  (cf.cached_feature_group_id = fg.cached_feature_group_id
               AND cf.cached_feature_group_id IS NOT NULL)
          OR  (cf.stream_feature_group_id = fg.stream_feature_group_id
               AND cf.stream_feature_group_id IS NOT NULL)
        WHERE  fg.name NOT LIKE '{META_PREFIX}%'
    """)

    # Distinct feature-view count per (feature group, feature name).
    usage = fetch_df(conn, """
        SELECT feature_group_id              AS fg_id,
               feature_name                  AS feature_name,
               COUNT(DISTINCT fv_id)         AS num_feature_views,
               GROUP_CONCAT(DISTINCT fv_name ORDER BY fv_name SEPARATOR ', ') AS feature_views
        FROM   feature_group_feature_usage_feature_view
        GROUP  BY feature_group_id, feature_name
    """)

    feat_df = all_feats.merge(usage, on=["fg_id", "feature_name"], how="left")
    feat_df["num_feature_views"] = feat_df["num_feature_views"].fillna(0).astype(int)
    feat_df["feature_views"] = feat_df["feature_views"].fillna("")
    feat_df["is_used"] = (feat_df["num_feature_views"] > 0).astype(int)
    feat_df = feat_df.sort_values(["fg_name", "feature_name"]).reset_index(drop=True)
    feat_df["feat_uid"] = feat_df.index + 1
    print(f"features: {len(feat_df)} | used: {int(feat_df['is_used'].sum())} | "
          f"unused: {int((feat_df['is_used'] == 0).sum())}")

    conn.close()

    # ---- Write feature groups ---------------------------------------------
    project = hopsworks.login()
    fs = project.get_feature_store()

    def upsert(name, df, pk, desc):
        fg = fs.get_or_create_feature_group(
            name=name, version=1, primary_key=pk, online_enabled=False,
            description=desc,
        )
        fg.insert(df, write_options={"wait_for_job": True})
        print(f"  wrote {name}: {len(df)} rows")
        return fg

    upsert("fs_meta_fg_created", fg_df, ["fg_id"],
           "Feature groups and their creation time (metadata snapshot)")
    upsert("fs_meta_td_created", td_df, ["td_id"],
           "Training datasets and their creation time (metadata snapshot)")
    upsert("fs_meta_feature_usage",
           feat_df[["feat_uid", "fg_id", "fg_name", "feature_name",
                    "num_feature_views", "feature_views", "is_used"]],
           ["feat_uid"],
           "Per-feature usage: number of feature views each FG feature appears in")

    print("DONE")


if __name__ == "__main__":
    main()
