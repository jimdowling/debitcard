"""
Superset dashboard over the feature-store metadata feature groups
(fs_meta_fg_created / fs_meta_td_created / fs_meta_feature_usage), read via Trino.

Charts:
  - KPIs: #feature groups, #training datasets, #features, #unused features
  - Feature groups created over time (cumulative line)
  - Training datasets created over time (cumulative line)
  - Feature views per feature  (usage bar, used features only)
  - Features used per feature group (bar)
  - Unused features (table list)
Idempotent — safe to re-run.
"""
import json
import hopsworks

DASH_TITLE = "Feature Store Metadata Overview"

# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
COUNT_METRIC = {"expressionType": "SQL", "sqlExpression": "COUNT(*)",
                "label": "count", "optionName": "m_count", "hasCustomLabel": True}
MAX_CUM = {"expressionType": "SIMPLE",
           "column": {"column_name": "cum_count", "type": "BIGINT"},
           "aggregate": "MAX", "label": "cum_count",
           "optionName": "m_cum", "hasCustomLabel": True}
MAX_NFV = {"expressionType": "SIMPLE",
           "column": {"column_name": "num_feature_views", "type": "BIGINT"},
           "aggregate": "MAX", "label": "feature_views",
           "optionName": "m_nfv", "hasCustomLabel": True}
SUM_USED = {"expressionType": "SIMPLE",
            "column": {"column_name": "is_used", "type": "BIGINT"},
            "aggregate": "SUM", "label": "features_used",
            "optionName": "m_used", "hasCustomLabel": True}
UNUSED_CNT = {"expressionType": "SQL",
              "sqlExpression": "SUM(CASE WHEN num_feature_views = 0 THEN 1 ELSE 0 END)",
              "label": "unused", "optionName": "m_unused", "hasCustomLabel": True}


# --------------------------------------------------------------------------- #
# Helpers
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


def ensure_dataset(api, database_id, schema, name, sql):
    for ds in list_all(api, "dataset"):
        if ds.get("table_name") == name and ds.get("schema") == schema:
            return ds["id"]
    return api.create_dataset(database_id=database_id, table_name=name,
                              schema=schema, sql=sql)["id"]


def find_trino_database(api):
    for database in api.list_databases()["result"]:
        if "trino" in database.get("database_name", "").lower():
            return database["id"]
    raise RuntimeError("No Trino database connection found in Superset")


def replace_chart(api, slice_name, **kwargs):
    for c in list_all(api, "chart"):
        if c.get("slice_name") == slice_name:
            api.delete_chart(c["id"])
    return api.create_chart(slice_name=slice_name, **kwargs)["id"]


# ---- param builders --------------------------------------------------------
def p_bignum(metric, fmt="SMART_NUMBER", subheader=""):
    return json.dumps({"viz_type": "big_number_total", "metric": metric,
                       "adhoc_filters": [], "y_axis_format": fmt,
                       "subheader": subheader})


def p_cum_line(metric):
    return json.dumps({
        "viz_type": "echarts_timeseries_line", "x_axis": "created",
        "time_grain_sqla": "PT1M", "metrics": [metric], "groupby": [],
        "adhoc_filters": [], "row_limit": 10000, "show_legend": False,
        "markerEnabled": True, "y_axis_format": ",d",
        "x_axis_title": "Created", "y_axis_title": "Cumulative count",
    })


def p_bar(x_axis, metric, limit=60, filters=None, horizontal=True):
    return json.dumps({
        "viz_type": "echarts_timeseries_bar", "x_axis": x_axis,
        "x_axis_force_categorical": True, "metrics": [metric], "groupby": [],
        "adhoc_filters": filters or [], "row_limit": limit,
        "orientation": "horizontal" if horizontal else "vertical",
        "order_desc": True, "timeseries_limit_metric": metric,
        "x_axis_sort": metric["label"], "x_axis_sort_asc": False,
        "show_legend": False, "y_axis_format": ",d",
    })


def p_table_raw(columns, filters=None, order_col=None, limit=200):
    return json.dumps({
        "viz_type": "table", "query_mode": "raw", "all_columns": columns,
        "adhoc_filters": filters or [], "row_limit": limit,
        "order_by_cols": [json.dumps([order_col, True])] if order_col else [],
        "table_timestamp_format": "smart_date",
    })


def p_table_agg(groupby, metrics, order_label, limit=50):
    return json.dumps({
        "viz_type": "table", "query_mode": "aggregate", "groupby": groupby,
        "metrics": metrics, "adhoc_filters": [], "row_limit": limit,
        "order_by_cols": [json.dumps([order_label, False])],
        "show_cell_bars": True,
    })


FILTER_USED = [{"expressionType": "SQL", "sqlExpression": "num_feature_views > 0",
                "clause": "WHERE"}]
FILTER_UNUSED = [{"expressionType": "SQL", "sqlExpression": "num_feature_views = 0",
                  "clause": "WHERE"}]


# --------------------------------------------------------------------------- #
# Layout
# --------------------------------------------------------------------------- #
def build_position_json(ids, slices, title):
    layout = {
        "DASHBOARD_VERSION_KEY": "v2",
        "ROOT_ID": {"type": "ROOT", "id": "ROOT_ID", "children": ["GRID_ID"]},
        "GRID_ID": {"type": "GRID", "id": "GRID_ID", "children": [],
                    "parents": ["ROOT_ID"]},
        "HEADER_ID": {"id": "HEADER_ID", "type": "HEADER", "meta": {"text": title}},
    }

    def chart(key, w, h):
        nid = f"CHART-{key}"
        layout[nid] = {"type": "CHART", "id": nid, "children": [],
                       "parents": ["ROOT_ID", "GRID_ID"],
                       "meta": {"width": w, "height": h,
                                "chartId": ids[key], "sliceName": slices[key]}}
        return nid

    def row(rid, kids):
        layout[rid] = {"type": "ROW", "id": rid, "children": kids,
                       "parents": ["ROOT_ID", "GRID_ID"],
                       "meta": {"background": "BACKGROUND_TRANSPARENT"}}
        for c in kids:
            layout[c]["parents"] = ["ROOT_ID", "GRID_ID", rid]
        layout["GRID_ID"]["children"].append(rid)

    row("R1", [chart("kpi_fg", 3, 28), chart("kpi_td", 3, 28),
               chart("kpi_feat", 3, 28), chart("kpi_unused", 3, 28)])
    row("R2", [chart("fg_time", 6, 50), chart("td_time", 6, 50)])
    row("R3", [chart("usage_feat", 6, 70), chart("used_per_fg", 6, 70)])
    row("R4", [chart("unused_tbl", 12, 60)])
    return json.dumps(layout)


def ensure_dashboard(api, title, ids, slices):
    pos = build_position_json(ids, slices, title)
    did = next((d["id"] for d in list_all(api, "dashboard")
                if d.get("dashboard_title") == title), None)
    if did is None:
        did = api.create_dashboard(dashboard_title=title, published=True,
                                   position_json=pos)["id"]
    else:
        api.update_dashboard(did, dashboard_title=title, published=True,
                             position_json=pos)
    for cid in ids.values():
        api.update_chart(cid, dashboards=[did])
    return did


# --------------------------------------------------------------------------- #
def main():
    project = hopsworks.login()
    api = project.get_superset_api()
    schema = f"{project.name}_featurestore"
    database_id = find_trino_database(api)

    ds_fg = ensure_dataset(api, database_id, schema, "fs_meta_fg_created",
                           f"SELECT * FROM delta.{schema}.fs_meta_fg_created_1")
    ds_td = ensure_dataset(api, database_id, schema, "fs_meta_td_created",
                           f"SELECT * FROM delta.{schema}.fs_meta_td_created_1")
    ds_use = ensure_dataset(api, database_id, schema, "fs_meta_feature_usage",
                            f"SELECT * FROM delta.{schema}.fs_meta_feature_usage_1")
    print("datasets:", ds_fg, ds_td, ds_use)

    def C(name, viz, ds, params):
        return replace_chart(api, slice_name=name, viz_type=viz,
                             datasource_id=ds, params=params)

    ids = {
        "kpi_fg":   C("Feature Groups", "big_number_total", ds_fg,
                      p_bignum(COUNT_METRIC, ",d", "feature groups")),
        "kpi_td":   C("Training Datasets", "big_number_total", ds_td,
                      p_bignum(COUNT_METRIC, ",d", "training datasets")),
        "kpi_feat": C("Total Features", "big_number_total", ds_use,
                      p_bignum(COUNT_METRIC, ",d", "features across FGs")),
        "kpi_unused": C("Unused Features", "big_number_total", ds_use,
                        p_bignum(UNUSED_CNT, ",d", "in no feature view")),

        "fg_time": C("Feature Groups Created Over Time", "echarts_timeseries_line",
                     ds_fg, p_cum_line(MAX_CUM)),
        "td_time": C("Training Datasets Created Over Time", "echarts_timeseries_line",
                     ds_td, p_cum_line(MAX_CUM)),

        "usage_feat": C("Feature Views per Feature (used)", "echarts_timeseries_bar",
                        ds_use, p_bar("feature_name", MAX_NFV, limit=60,
                                      filters=FILTER_USED, horizontal=True)),
        "used_per_fg": C("Features Used per Feature Group", "echarts_timeseries_bar",
                         ds_use, p_bar("fg_name", SUM_USED, limit=30,
                                       horizontal=True)),

        "unused_tbl": C("Unused Features (in no feature view)", "table", ds_use,
                        p_table_raw(["fg_name", "feature_name"],
                                    filters=FILTER_UNUSED, order_col="fg_name",
                                    limit=300)),
    }
    slices = {
        "kpi_fg": "Feature Groups", "kpi_td": "Training Datasets",
        "kpi_feat": "Total Features", "kpi_unused": "Unused Features",
        "fg_time": "Feature Groups Created Over Time",
        "td_time": "Training Datasets Created Over Time",
        "usage_feat": "Feature Views per Feature (used)",
        "used_per_fg": "Features Used per Feature Group",
        "unused_tbl": "Unused Features (in no feature view)",
    }

    did = ensure_dashboard(api, DASH_TITLE, ids, slices)
    print("dashboard_id:", did)
    print(f"Dashboard URL: https://hopsworks.ai.local/hopsworks-api/superset/superset/dashboard/{did}/")


if __name__ == "__main__":
    main()
