# OKR ML-Platform Dashboards

Three Python programs that turn Hopsworks feature-store **metadata** into an
executive **OKR dashboard** in Apache Superset, following the specification in
[`okrs.md`](./okrs.md).

| Step | Program | What it does |
|---|---------|--------------|
| 1 | [`tag_feature_groups.py`](./tag_feature_groups.py) | Registers the global tag schemas and tags every feature group with `lifecycle_status` + `team_owner`. **Run first.** |
| 2 | [`build_okr_meta_fgs.py`](./build_okr_meta_fgs.py) | Reads the Hopsworks metadata tables from MySQL and writes the `okr_*` meta **feature groups**. |
| 3 | [`build_okr_dashboards.py`](./build_okr_dashboards.py) | Builds the Superset Trino datasets, the 10 OKR charts, and the tabbed dashboard on top of the `okr_*` feature groups. |

[`create-okr-dashboards.sh`](./create-okr-dashboards.sh) runs all three steps in
order (see [How to run](#how-to-run)).

All three are **project-agnostic** — they discover the current project from
`project.name` / `project.id` (via `hopsworks.login()`) and never hard-code a
project, feature store, or feature-group name.

---

## Prerequisites

* Run on a Hopsworks host (or anywhere `hopsworks.login()` is configured) using
  the project venv: `/srv/hops/venv/bin/python3`.
* Python deps (already present in the Hopsworks venv): `hopsworks`, `pymysql`,
  `pandas`.
* **HOPS_ADMIN role (for step 1 only).** `tag_feature_groups.py` registers two
  global tag *schemas* (`lifecycle_status`, `team_owner`). **Registering a tag
  schema requires the Hopsworks platform-administrator role (HOPS_ADMIN)** — a
  project Data Owner is *not* sufficient. If you are not an admin, ask a platform
  admin to run step 1 once (it registers the schemas and tags the feature
  groups); afterwards any project member can re-run it, because re-tagging needs
  no admin rights once the schemas exist. The program raises a clear error if you
  lack the role.
* MySQL access to the Hopsworks metadata DB (for step 2). Host/user/database
  have sensible defaults at the top of `build_okr_meta_fgs.py`; the **password is
  never hard-coded** — it must come from the environment:

  ```bash
  export HOPSWORKS_MYSQL_PASSWORD=...        # required
  # optional overrides:
  export HOPSWORKS_MYSQL_HOST=mysql.service.consul
  export HOPSWORKS_MYSQL_USER=hopsworksroot
  export HOPSWORKS_MYSQL_DATABASE=hopsworks
  ```

---

## How to run

The simplest way is the wrapper script, which runs all three steps in order and
stops on the first error:

```bash
cd okr_dashboards
export HOPSWORKS_MYSQL_PASSWORD=...        # required (not stored in source)
./create-okr-dashboards.sh
```

`create-okr-dashboards.sh` honours these optional env vars: `PYTHON` (interpreter,
default `/srv/hops/venv/bin/python3`), `HOPSWORKS_MYSQL_HOST`,
`HOPSWORKS_MYSQL_USER`, `HOPSWORKS_MYSQL_DATABASE`. It errors out early if
`HOPSWORKS_MYSQL_PASSWORD` is unset.

Or run the three programs by hand, in the same order:

```bash
cd okr_dashboards
export HOPSWORKS_MYSQL_PASSWORD=...

# 1. tag the feature groups (HOPS_ADMIN required to register the tag schemas)
/srv/hops/venv/bin/python3 tag_feature_groups.py

# 2. copy metadata into okr_* feature groups
/srv/hops/venv/bin/python3 build_okr_meta_fgs.py

# 3. build the Superset datasets, charts and dashboard
/srv/hops/venv/bin/python3 build_okr_dashboards.py
```

Run them **in order** — step 2 reads the lifecycle tags step 1 applies (untagged
feature groups default to `rnd` / `data_platform`), and step 3 reads the feature
groups step 2 creates. Step 3 prints the dashboard URL, e.g.
`https://<host>/hopsworks-api/superset/superset/dashboard/<id>/`.

All three scripts are **idempotent**: tags, feature groups (upsert by primary
key), datasets, charts and the dashboard can be re-run safely. Step 3 is also
**ID-stable** — it *updates charts in place* rather than deleting and recreating
them, so a dashboard already open in a browser does not break on re-run.

> **If charts "spin" forever:** the browser is requesting a stale (deleted) chart
> ID, so Superset returns 400 and the chart never resolves. First hard-refresh
> (Ctrl/Cmd-Shift-R). If it persists, the dashboard's slice links are polluted by
> earlier chart churn — delete the dashboard and let step 3 recreate it fresh:
>
> ```python
> import hopsworks
> api = hopsworks.login().get_superset_api()
> for d in api.list_dashboards()["result"]:
>     if d["dashboard_title"].startswith("OKR"):
>         api.delete_dashboard(d["id"])
> # then re-run build_okr_dashboards.py  (new dashboard id, clean links)
> ```
>
> The ID-stable chart updates in step 3 prevent this churn going forward.

---

## Why feature groups need tags

The OKR charts track the pipeline lifecycle **R&D → UAT → QA → Production**.
Hopsworks does not store a lifecycle status natively, so `tag_feature_groups.py`
attaches it as a **tag** on each feature group:

* `lifecycle_status` — one of `rnd`, `uat`, `qa`, `production`
* `team_owner` — owning team (`fraud`, `payments`, `risk`, `data_platform`)

The script spreads the project's feature groups across the four stages
deterministically (oldest = most mature = `production`) so the funnel and OKR
counts are populated for testing. Re-tag manually any time with
`fg.add_tag("lifecycle_status", "production")`.

---

## Table mapping: `okrs.md` logical schema → real Hopsworks metadata

`okrs.md` defines an idealized logical schema (`hs_feature_views`, `hs_features`,
…). Those tables do not exist; `build_okr_meta_fgs.py` maps them to the **real**
Hopsworks MySQL tables (in the `hopsworks` database) and materializes them as
`okr_*` feature groups:

| `okrs.md` logical table | Real source table(s) | Meta feature group |
|---|---|---|
| `hs_feature_views` (models) | `feature_group` + tags | `okr_hs_feature_views` |
| `hs_features` | `cached_feature` + `feature_group` + tags | `okr_hs_features` |
| `hs_feature_group_mapping` (reuse) | `feature_group_feature_usage_derived_feature_group` | `okr_hs_feature_group_mapping` |
| `hs_feature_metrics` | per-feature metric values | `okr_hs_feature_metrics` |
| `hs_metric_mappings` | defined in step 2 | `okr_hs_metric_mappings` |
| `hs_infrastructure_costs` | synthesized per team | `okr_hs_infrastructure_costs` |
| `status_tag` | `feature_store_tag` + `feature_store_tag_value` | (status/team columns) |

> **Note — "models = feature views".** `okrs.md` defines a model as a feature
> view. This project currently has **0** feature views, so each **feature group**
> is treated as a deployable model/pipeline. Real feature reuse comes from
> `feature_group_feature_usage_derived_feature_group` (which derived feature
> group consumes which source feature).

### Real vs. synthesized data

* **Real** (copied from MySQL): feature groups, features, parent/child lineage &
  feature reuse, the lifecycle/team **tags** you apply.
* **Synthesized** (clearly marked in `build_okr_meta_fgs.py`, because the project
  has no such source): the historical lifecycle **timeline** (so time-series /
  time-to-market / stagnation charts are meaningful — the real feature groups
  were all created the same day), per-feature **storage size**, and the per-team
  **infrastructure cost** layer (`annual_run_rate`, `inference_hits`). `okrs.md`
  itself treats infrastructure cost as static input.

---

## The dashboard

**Title:** *OKR — ML Platform Executive Overview* — two tabs, brand colors from
`okrs.md` (`#F58025`, `#EF6A00`, `#0069AA`, `#333F48`, `#484848`).

**Tab 1 — CIO Executive Overview**
1. `1.1` OKR Features in Production (big number, target 1,000)
2. `1.2` OKR Models in Production (big number, target 20)
3. `1.3` Historical Feature Reuse Trend (time-series line)
4. `1.4` Pipeline Lifecycle Funnel (`rnd → uat → qa → production`)
5. `1.5` Feature Duplication Waste Factor (horizontal bar, zero-division safe)
6. `1.6` Model Time-to-Market Velocity (gauge, 0–180 days, 30-day target)
7. `1.7` AI ROI Efficiency Ratio (mixed: inference-hits bars + hits-per-$ line)

**Tab 2 — Data Analyst Drill-Down**
1. `2.1` Orphaned Features Storage Cost (table + totals)
2. `2.2` Feature Group Hot-Spotting / blast-radius (bar)
3. `2.3` Pipeline Stagnation Alert Grid (`uat`/`qa` idle > 45 days)

Each chart is saved with a Superset `query_context`, so it renders without first
being opened in the UI.

---

## Cleanup

```python
import hopsworks
project = hopsworks.login()
fs = project.get_feature_store()
api = project.get_superset_api()

# dashboard + charts + datasets
for d in api.list_dashboards()["result"]:
    if d["dashboard_title"].startswith("OKR"):
        api.delete_dashboard(d["id"])
# (delete the okr_* charts/datasets similarly by name)

# meta feature groups
for name in ["okr_hs_feature_views", "okr_hs_features",
             "okr_hs_feature_group_mapping", "okr_hs_feature_metrics",
             "okr_hs_metric_mappings", "okr_hs_infrastructure_costs"]:
    try:
        fs.get_feature_group(name, version=1).delete()
    except Exception:
        pass
```
