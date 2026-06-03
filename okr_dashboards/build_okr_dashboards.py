"""
OKR dashboards — Superset charts + tabbed dashboard.

Reads the `okr_*` meta feature groups (created by build_okr_meta_fgs.py) through
the project's Trino connection and builds the OKR dashboard described in
okrs.md:

  TAB 1 — CIO Executive Overview
    1.1  OKR Features Progression        big number (target 1,000)
    1.2  OKR Models Progression          big number (target 20)
    1.3  Historical Feature Reuse Trend  time-series line
    1.4  Pipeline Lifecycle Funnel       funnel (rnd -> uat -> qa -> production)
    1.5  Feature Duplication Waste Factor horizontal bar
    1.6  Model Time-to-Market Velocity   gauge (0-180d, target 30d)
    1.7  AI ROI Efficiency Ratio         mixed (hits bars + ratio line)

  TAB 2 — Data Analyst Drill-Down
    2.1  Orphaned Features Storage Cost  table + totals
    2.2  Feature Group Hot-Spotting      bar
    2.3  Pipeline Stagnation Alert Grid  table

The script is project-agnostic: the Trino schema is derived from `project.name`.
It is idempotent and ID-STABLE — datasets are replaced by name, while charts and
the dashboard are *updated in place* (same id) on re-run, so a dashboard already
open in a browser does not break when the script is re-run. Each chart also gets
a saved `query_context` so it renders without a UI visit.

Uses the hops-superset SDK wrapper (`project.get_superset_api()`).
"""
import json
import hopsworks

# --------------------------------------------------------------------------- #
# Brand identity — design tokens from okrs.md
# --------------------------------------------------------------------------- #
PRIMARY_ACCENT_1 = "#F58025"   # KPIs, main bars, focus points
PRIMARY_ACCENT_2 = "#EF6A00"   # secondary bars, risk elements
SECONDARY_ACCENT = "#0069AA"   # trend lines, gauges, highlights
STRUCTURAL_TEXT  = "#333F48"
NEUTRAL_ACCENT   = "#484848"

# CY2027 OKR targets
FEATURES_TARGET = 1000
MODELS_TARGET = 20

DASH_TITLE = "OKR — ML Platform Executive Overview"
HOST = "hopsworks.ai.local"


# --------------------------------------------------------------------------- #
# Superset helpers (per hops-superset skill)
# --------------------------------------------------------------------------- #
def list_all(api, resource):
    items, page = [], 0
    while True:
        j = api._request("GET", f"/api/v1/{resource}/?q=(page:{page},page_size:100)")
        batch = j.get("result", [])
        items.extend(batch)
        if len(batch) < 100:
            break
        page += 1
    return items


def find_trino_db_id(api):
    for db in api.list_databases()["result"]:
        if "trino" in db.get("database_name", "").lower():
            return db["id"]
    raise RuntimeError("No Trino database connection found in Superset")


def ensure_dataset(api, db_id, schema, name, sql):
    """Reuse the dataset if it exists (id stable); else create it."""
    for ds in list_all(api, "dataset"):
        if ds.get("table_name") == name and ds.get("schema") == schema:
            api.update_dataset(ds["id"], sql=sql)
            return ds["id"]
    return api.create_dataset(database_id=db_id, table_name=name,
                              schema=schema, sql=sql)["id"]


# --------------------------------------------------------------------------- #
# Metric / query builders
# --------------------------------------------------------------------------- #
def count_metric(label):
    return {"expressionType": "SQL", "sqlExpression": "COUNT(*)",
            "label": label, "optionName": f"m_{label}", "hasCustomLabel": True}


def agg_metric(col, label, aggregate="SUM", ctype="DOUBLE"):
    return {"expressionType": "SIMPLE",
            "column": {"column_name": col, "type": ctype},
            "aggregate": aggregate, "label": label, "optionName": f"m_{label}",
            "hasCustomLabel": True}


def sql_filter(expr):
    return [{"expressionType": "SQL", "sqlExpression": expr, "clause": "WHERE"}]


def query(columns, metrics, orderby=None, where="", grain=None,
          is_ts=False, row_limit=1000, raw=False):
    q = {
        "filters": [], "extras": {"having": "", "where": where},
        "applied_time_extras": {}, "columns": columns,
        "metrics": [] if raw else metrics, "orderby": orderby or [],
        "annotation_layers": [], "row_limit": row_limit, "series_limit": 0,
        "order_desc": True, "url_params": {}, "custom_params": {},
        "custom_form_data": {}, "is_timeseries": is_ts,
    }
    if grain:
        q["extras"]["time_grain_sqla"] = grain
    return q


# --------------------------------------------------------------------------- #
def main():
    project = hopsworks.login()
    api = project.get_superset_api()
    schema = f"{project.name.lower()}_featurestore"
    trino = find_trino_db_id(api)
    print(f"Project={project.name}  Trino db id={trino}  schema={schema}")

    def tbl(name):
        return f"delta.{schema}.okr_hs_{name}_1"

    # ----------------------------------------------------------------- #
    # Virtual datasets (Trino SQL)
    # ----------------------------------------------------------------- #
    ds_views = ensure_dataset(api, trino, schema, "okr_views",
                              f"SELECT * FROM {tbl('feature_views')}")
    ds_feats = ensure_dataset(api, trino, schema, "okr_features",
                              f"SELECT * FROM {tbl('features')}")

    ds_reuse = ensure_dataset(api, trino, schema, "okr_reuse_trend", f"""
        SELECT month,
               SUM(cnt) OVER (ORDER BY month) AS cumulative_reused_features
        FROM (
            SELECT date_trunc('month', f.created_at) AS month,
                   COUNT(DISTINCT m.feature_name)    AS cnt
            FROM {tbl('feature_group_mapping')} m
            JOIN {tbl('features')} f
              ON f.feature_group_id = m.feature_group_id
             AND f.name = m.feature_name
            GROUP BY 1
        ) t
    """)

    ds_funnel = ensure_dataset(api, trino, schema, "okr_lifecycle_funnel", f"""
        SELECT status_tag,
               CASE status_tag WHEN 'rnd' THEN 1 WHEN 'uat' THEN 2
                               WHEN 'qa' THEN 3 WHEN 'production' THEN 4
                               ELSE 5 END AS stage_order,
               COUNT(*) AS model_count
        FROM {tbl('feature_views')}
        GROUP BY status_tag,
                 CASE status_tag WHEN 'rnd' THEN 1 WHEN 'uat' THEN 2
                                 WHEN 'qa' THEN 3 WHEN 'production' THEN 4
                                 ELSE 5 END
        ORDER BY stage_order
    """)

    ds_waste = ensure_dataset(api, trino, schema, "okr_waste_factor", f"""
        SELECT f.team_tag,
               1 - (CAST(COUNT(DISTINCT f.name) AS DOUBLE)
                    / NULLIF(COUNT(f.name), 0)) AS waste_factor,
               (1 - (CAST(COUNT(DISTINCT f.name) AS DOUBLE)
                     / NULLIF(COUNT(f.name), 0)))
                 * COALESCE(MAX(c.annual_run_rate), 0) AS wasted_spend
        FROM {tbl('features')} f
        LEFT JOIN {tbl('infrastructure_costs')} c ON c.team_tag = f.team_tag
        GROUP BY f.team_tag
        ORDER BY wasted_spend DESC
    """)

    ds_roi = ensure_dataset(api, trino, schema, "okr_roi_ratio", f"""
        SELECT team_tag, inference_hits, annual_run_rate,
               CAST(inference_hits AS DOUBLE)
                 / NULLIF(annual_run_rate, 0) AS roi_ratio
        FROM {tbl('infrastructure_costs')}
        ORDER BY roi_ratio DESC
    """)

    ds_orphan = ensure_dataset(api, trino, schema, "okr_orphaned_features", f"""
        SELECT f.fg_name, f.name AS feature_name, f.storage_size_bytes
        FROM {tbl('features')} f
        LEFT JOIN {tbl('feature_group_mapping')} m
          ON m.feature_group_id = f.feature_group_id AND m.feature_name = f.name
        WHERE m.feature_group_id IS NULL
    """)

    ds_hot = ensure_dataset(api, trino, schema, "okr_hotspot", f"""
        SELECT v.name AS feature_group,
               COUNT(DISTINCT m.feature_view_id) AS consuming_views
        FROM {tbl('feature_group_mapping')} m
        JOIN {tbl('feature_views')} v ON v.fv_id = m.feature_group_id
        GROUP BY v.name
        ORDER BY consuming_views DESC
    """)

    ds_stag = ensure_dataset(api, trino, schema, "okr_stagnation", f"""
        SELECT name, status_tag, team_tag, updated_at,
               date_diff('day', updated_at, now()) AS days_stagnant
        FROM {tbl('feature_views')}
        WHERE status_tag IN ('uat', 'qa')
          AND updated_at < date_add('day', -45, now())
        ORDER BY days_stagnant DESC
    """)
    print("datasets ready")

    ids, slices = {}, {}
    existing_charts = {c["slice_name"]: c["id"] for c in list_all(api, "chart")}

    def chart(key, name, viz, ds, params, queries):
        """Create or update (id-stable) a chart + persist its query_context."""
        params = {**params, "viz_type": viz, "datasource": f"{ds}__table",
                  "time_range": "No filter"}
        qc = {"datasource": {"id": ds, "type": "table"}, "force": False,
              "queries": queries, "form_data": params,
              "result_format": "json", "result_type": "full"}
        if name in existing_charts:
            # Update in place (id-stable). NOTE: `datasource_id` must NOT be sent
            # on a PUT (Superset rejects it with 422/500); datasets are id-stable
            # so the existing chart already points at the right datasource.
            cid = existing_charts[name]
            api.update_chart(cid, slice_name=name, viz_type=viz,
                             params=json.dumps(params))
        else:
            cid = api.create_chart(slice_name=name, viz_type=viz, datasource_id=ds,
                                   params=json.dumps(params))["id"]
        api.update_chart(cid, query_context=json.dumps(qc),
                         query_context_generation=False)
        ids[key] = cid
        slices[key] = name
        return cid

    # ----------------------------------------------------------------- #
    # TAB 1 — CIO Executive Overview
    # ----------------------------------------------------------------- #
    m = count_metric("prod_features")
    chart("okr_feat", "1.1 OKR Features in Production", "big_number_total", ds_feats,
          {"metric": m, "adhoc_filters": sql_filter("status_tag = 'production'"),
           "y_axis_format": ",d",
           "subheader": f"of {FEATURES_TARGET:,} target features (CY2027)"},
          [query([], [m], where="status_tag = 'production'")])

    m = count_metric("prod_models")
    chart("okr_model", "1.2 OKR Models in Production", "big_number_total", ds_views,
          {"metric": m, "adhoc_filters": sql_filter("status_tag = 'production'"),
           "y_axis_format": ",d",
           "subheader": f"of {MODELS_TARGET} target models (CY2027)"},
          [query([], [m], where="status_tag = 'production'")])

    m = agg_metric("cumulative_reused_features", "cumulative_reused_features",
                   "SUM", "BIGINT")
    chart("reuse", "1.3 Historical Feature Reuse Trend", "echarts_timeseries_line",
          ds_reuse,
          {"x_axis": "month", "time_grain_sqla": "P1M", "metrics": [m],
           "groupby": [], "adhoc_filters": [], "row_limit": 10000,
           "show_legend": False, "markerEnabled": True, "y_axis_format": ",d",
           "x_axis_title": "Month", "y_axis_title": "Cumulative reused features"},
          [query(["month"], [m], orderby=[["month", True]], row_limit=10000)])

    m = agg_metric("model_count", "model_count", "SUM", "BIGINT")
    chart("funnel", "1.4 Pipeline Lifecycle Funnel", "funnel", ds_funnel,
          {"groupby": ["status_tag"], "metric": m, "adhoc_filters": [],
           "row_limit": 10, "sort_by_metric": False,
           "label_type": "key_value_percent"},
          [query(["status_tag"], [m],
                 orderby=[[{"expressionType": "SQL",
                            "sqlExpression": "MIN(stage_order)",
                            "label": "stage_order"}, True]])])

    m = agg_metric("wasted_spend", "wasted_spend")
    chart("waste", "1.5 Feature Duplication Waste Factor", "echarts_timeseries_bar",
          ds_waste,
          {"x_axis": "team_tag", "x_axis_force_categorical": True, "metrics": [m],
           "groupby": [], "adhoc_filters": [], "row_limit": 50,
           "orientation": "horizontal", "order_desc": True,
           "timeseries_limit_metric": m, "x_axis_sort": "wasted_spend",
           "x_axis_sort_asc": False, "show_legend": False, "y_axis_format": "$,.0f",
           "x_axis_title": "Team", "y_axis_title": "Wasted spend ($/yr)"},
          [query(["team_tag"], [m], orderby=[[m, False]], row_limit=50)])

    m = agg_metric("ttm_days", "avg_days_to_deploy", "AVG")
    chart("ttm", "1.6 Model Time-to-Market Velocity", "gauge_chart", ds_views,
          {"groupby": [], "metric": m,
           "adhoc_filters": sql_filter("status_tag = 'production'"),
           "row_limit": 10, "min_val": 0, "max_val": 180, "start_angle": 225,
           "end_angle": -45, "intervals": "30,180", "interval_color_indices": "2,4",
           "show_pointer": True, "show_axis_tick": True,
           "value_formatter": "{value} days"},
          [query([], [m], where="status_tag = 'production'", row_limit=10)])

    m_hits = agg_metric("inference_hits", "inference_hits", "SUM", "BIGINT")
    m_roi = agg_metric("roi_ratio", "roi_ratio", "SUM")
    chart("roi", "1.7 AI ROI Efficiency Ratio", "mixed_timeseries", ds_roi,
          {"x_axis": "team_tag", "x_axis_force_categorical": True,
           "metrics": [m_hits], "metrics_b": [m_roi], "groupby": [], "groupby_b": [],
           "adhoc_filters": [], "adhoc_filters_b": [], "row_limit": 50,
           "show_legend": True, "yAxisIndex": 0, "yAxisIndexB": 1,
           "y_axis_format": ",d", "y_axis_format_secondary": ",.2f",
           "seriesType": "bar", "seriesTypeB": "line", "x_axis_title": "Team",
           "y_axis_title": "Inference hits",
           "y_axis_title_secondary": "Hits per $"},
          [query(["team_tag"], [m_hits], orderby=[[m_hits, False]], row_limit=50),
           query(["team_tag"], [m_roi], orderby=[[m_roi, False]], row_limit=50)])

    # ----------------------------------------------------------------- #
    # TAB 2 — Data Analyst Drill-Down
    # ----------------------------------------------------------------- #
    m = agg_metric("storage_size_bytes", "storage_bytes", "SUM", "BIGINT")
    chart("orphan", "2.1 Orphaned Features Storage Cost", "table", ds_orphan,
          {"query_mode": "aggregate", "groupby": ["fg_name", "feature_name"],
           "metrics": [m], "adhoc_filters": [], "row_limit": 500,
           "order_by_cols": [json.dumps(["storage_bytes", False])],
           "show_cell_bars": True, "show_totals": True},
          [query(["fg_name", "feature_name"], [m], orderby=[[m, False]],
                 row_limit=500)])

    m = agg_metric("consuming_views", "consuming_views", "SUM", "BIGINT")
    chart("hotspot", "2.2 Feature Group Hot-Spotting (Blast Radius)",
          "echarts_timeseries_bar", ds_hot,
          {"x_axis": "feature_group", "x_axis_force_categorical": True,
           "metrics": [m], "groupby": [], "adhoc_filters": [], "row_limit": 50,
           "orientation": "horizontal", "order_desc": True,
           "timeseries_limit_metric": m, "x_axis_sort": "consuming_views",
           "x_axis_sort_asc": False, "show_legend": False, "y_axis_format": ",d",
           "x_axis_title": "Feature group", "y_axis_title": "Consuming models"},
          [query(["feature_group"], [m], orderby=[[m, False]], row_limit=50)])

    chart("stagnation", "2.3 Pipeline Stagnation Alert Grid", "table", ds_stag,
          {"query_mode": "raw",
           "all_columns": ["name", "status_tag", "team_tag", "updated_at",
                           "days_stagnant"],
           "adhoc_filters": [], "row_limit": 200,
           "order_by_cols": [json.dumps(["days_stagnant", False])],
           "table_timestamp_format": "smart_date",
           "conditional_formatting": [{"colName": "days_stagnant", "operator": ">",
                                       "targetValue": 90,
                                       "colorScheme": PRIMARY_ACCENT_2}]},
          [query(["name", "status_tag", "team_tag", "updated_at", "days_stagnant"],
                 [], orderby=[["days_stagnant", False]], row_limit=200, raw=True)])

    print("charts ready:", ids)

    # ----------------------------------------------------------------- #
    # Dashboard layout (two tabs) + brand colours
    # ----------------------------------------------------------------- #
    did = ensure_dashboard(api, DASH_TITLE, ids, slices)
    for cid in ids.values():
        api.update_chart(cid, dashboards=[did])

    print(f"\nDashboard id: {did}")
    print(f"Dashboard URL: "
          f"https://{HOST}/hopsworks-api/superset/superset/dashboard/{did}/")


# --------------------------------------------------------------------------- #
# Layout — tabbed dashboard
# --------------------------------------------------------------------------- #
LABEL_COLORS = {
    "production": PRIMARY_ACCENT_1, "qa": SECONDARY_ACCENT,
    "uat": NEUTRAL_ACCENT, "rnd": STRUCTURAL_TEXT,
    "wasted_spend": PRIMARY_ACCENT_1, "consuming_views": PRIMARY_ACCENT_2,
    "cumulative_reused_features": SECONDARY_ACCENT,
    "inference_hits": PRIMARY_ACCENT_1, "roi_ratio": SECONDARY_ACCENT,
    "avg_days_to_deploy": SECONDARY_ACCENT, "model_count": PRIMARY_ACCENT_1,
}


def build_position_json(ids, slices, title):
    layout = {
        "DASHBOARD_VERSION_KEY": "v2",
        "ROOT_ID": {"type": "ROOT", "id": "ROOT_ID", "children": ["GRID_ID"]},
        "GRID_ID": {"type": "GRID", "id": "GRID_ID", "children": ["TABS-OKR"],
                    "parents": ["ROOT_ID"]},
        "HEADER_ID": {"id": "HEADER_ID", "type": "HEADER", "meta": {"text": title}},
        "TABS-OKR": {"type": "TABS", "id": "TABS-OKR",
                     "children": ["TAB-CIO", "TAB-ANALYST"],
                     "parents": ["ROOT_ID", "GRID_ID"]},
        "TAB-CIO": {"type": "TAB", "id": "TAB-CIO", "children": [],
                    "parents": ["ROOT_ID", "GRID_ID", "TABS-OKR"],
                    "meta": {"text": "CIO Executive Overview"}},
        "TAB-ANALYST": {"type": "TAB", "id": "TAB-ANALYST", "children": [],
                        "parents": ["ROOT_ID", "GRID_ID", "TABS-OKR"],
                        "meta": {"text": "Data Analyst Drill-Down"}},
    }

    def cell(key, w, h):
        nid = f"CHART-{key}"
        layout[nid] = {"type": "CHART", "id": nid, "children": [],
                       "meta": {"width": w, "height": h,
                                "chartId": ids[key], "sliceName": slices[key]}}
        return nid

    def row(rid, tab, kids):
        layout[rid] = {"type": "ROW", "id": rid, "children": kids,
                       "parents": ["ROOT_ID", "GRID_ID", "TABS-OKR", tab],
                       "meta": {"background": "BACKGROUND_TRANSPARENT"}}
        for c in kids:
            layout[c]["parents"] = ["ROOT_ID", "GRID_ID", "TABS-OKR", tab, rid]
        layout[tab]["children"].append(rid)

    # Tab 1
    row("R1", "TAB-CIO", [cell("okr_feat", 6, 40), cell("okr_model", 6, 40)])
    row("R2", "TAB-CIO", [cell("reuse", 8, 55), cell("funnel", 4, 55)])
    row("R3", "TAB-CIO", [cell("waste", 6, 55), cell("ttm", 6, 55)])
    row("R4", "TAB-CIO", [cell("roi", 12, 55)])
    # Tab 2
    row("R5", "TAB-ANALYST", [cell("orphan", 6, 60), cell("hotspot", 6, 60)])
    row("R6", "TAB-ANALYST", [cell("stagnation", 12, 55)])
    return json.dumps(layout)


def ensure_dashboard(api, title, ids, slices):
    pos = build_position_json(ids, slices, title)
    # NOTE: color_scheme must be a valid registered scheme name (never "") or the
    # dashboard colour manager throws on render and every chart sits spinning.
    meta = json.dumps({"color_scheme": "supersetColors",
                       "label_colors": LABEL_COLORS})
    did = next((d["id"] for d in list_all(api, "dashboard")
                if d.get("dashboard_title") == title), None)
    if did is None:
        did = api.create_dashboard(dashboard_title=title, published=True,
                                   position_json=pos, json_metadata=meta)["id"]
    else:
        api.update_dashboard(did, dashboard_title=title, published=True,
                             position_json=pos, json_metadata=meta)
    return did


if __name__ == "__main__":
    main()
