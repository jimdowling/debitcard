"""Build a Superset dashboard for the trans_crd_authrztn feature group.

8 charts: 3 KPIs, decision pie, monthly trend, network bar, entry-type bar,
and a VAA risk-score histogram. Idempotent — safe to re-run.
"""
import json
import hopsworks

PROJECT_NAME = "visa"
FG_NAME, FG_VERSION = "trans_crd_authrztn", 1
DASHBOARD_TITLE = "Card Authorization & Fraud Overview"

# ---- reusable metric blocks ------------------------------------------------
COUNT_METRIC = {
    "expressionType": "SQL", "sqlExpression": "COUNT(*)",
    "label": "count", "optionName": "metric_count", "hasCustomLabel": True,
}
SUM_AMOUNT = {
    "expressionType": "SQL", "sqlExpression": "SUM(trans_amt)",
    "label": "total_amount", "optionName": "metric_sum_amt", "hasCustomLabel": True,
}
DECLINE_RATE = {
    "expressionType": "SQL",
    "sqlExpression": "100.0 * SUM(CASE WHEN dfnse_edge_trans_decsn_typ_code = 'D' THEN 1 ELSE 0 END) / COUNT(*)",
    "label": "decline_rate_pct", "optionName": "metric_decline_rate", "hasCustomLabel": True,
}


# ---- generic helpers -------------------------------------------------------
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


def ensure_dataset(api, database_id, schema, name, sql):
    for ds in list_all(api, "dataset"):
        if ds.get("table_name") == name and ds.get("schema") == schema:
            return ds["id"]
    return api.create_dataset(
        database_id=database_id, table_name=name, schema=schema, sql=sql,
    )["id"]


def replace_chart(api, slice_name, **kwargs):
    for c in list_all(api, "chart"):
        if c.get("slice_name") == slice_name:
            api.delete_chart(c["id"])
    return api.create_chart(slice_name=slice_name, **kwargs)["id"]


def build_position_json(chart_ids, chart_slices, title):
    layout = {
        "DASHBOARD_VERSION_KEY": "v2",
        "ROOT_ID": {"type": "ROOT", "id": "ROOT_ID", "children": ["GRID_ID"]},
        "GRID_ID": {"type": "GRID", "id": "GRID_ID", "children": [], "parents": ["ROOT_ID"]},
        "HEADER_ID": {"id": "HEADER_ID", "type": "HEADER", "meta": {"text": title}},
    }

    def chart(key, width, height):
        nid = f"CHART-{key}"
        layout[nid] = {
            "type": "CHART", "id": nid, "children": [],
            "parents": ["ROOT_ID", "GRID_ID"],
            "meta": {"width": width, "height": height,
                     "chartId": chart_ids[key], "sliceName": chart_slices[key]},
        }
        return nid

    def row(row_id, children):
        layout[row_id] = {
            "type": "ROW", "id": row_id, "children": children,
            "parents": ["ROOT_ID", "GRID_ID"],
            "meta": {"background": "BACKGROUND_TRANSPARENT"},
        }
        for c in children:
            layout[c]["parents"] = ["ROOT_ID", "GRID_ID", row_id]
        layout["GRID_ID"]["children"].append(row_id)

    # Row 1: three KPIs across the top
    row("ROW-1", [chart("total", 4, 40), chart("volume", 4, 40), chart("decline", 4, 40)])
    # Row 2: decision pie + monthly trend
    row("ROW-2", [chart("decision", 5, 55), chart("trend", 7, 55)])
    # Row 3: network bar + entry-type bar
    row("ROW-3", [chart("network", 6, 55), chart("entry", 6, 55)])
    # Row 4: risk-score histogram full width
    row("ROW-4", [chart("risk_hist", 12, 55)])
    return json.dumps(layout)


def ensure_dashboard(api, title, chart_ids, chart_slices):
    position_json = build_position_json(chart_ids, chart_slices, title)
    dashboard_id = next(
        (d["id"] for d in list_all(api, "dashboard")
         if d.get("dashboard_title") == title), None,
    )
    if dashboard_id is None:
        dashboard_id = api.create_dashboard(
            dashboard_title=title, published=True, position_json=position_json,
        )["id"]
    else:
        api.update_dashboard(
            dashboard_id, dashboard_title=title, published=True,
            position_json=position_json,
        )
    for cid in chart_ids.values():
        api.update_chart(cid, dashboards=[dashboard_id])
    return dashboard_id


def main():
    project = hopsworks.login()
    api = project.get_superset_api()

    trino_db_id = find_trino_db_id(api)
    schema = f"{PROJECT_NAME}_featurestore"
    sql = f"SELECT * FROM delta.{schema}.{FG_NAME}_{FG_VERSION}"
    dataset_id = ensure_dataset(api, trino_db_id, schema, FG_NAME, sql)
    print(f"dataset_id={dataset_id}")

    def chart(key, slice_name, viz_type, params):
        cid = replace_chart(
            api, slice_name=slice_name, viz_type=viz_type,
            datasource_id=dataset_id, params=json.dumps(params),
        )
        print(f"  chart {slice_name!r} -> {cid}")
        return key, cid, slice_name

    specs = [
        # 1. Total transactions KPI
        chart("total", "Total Transactions", "big_number_total", {
            "viz_type": "big_number_total", "metric": COUNT_METRIC,
            "adhoc_filters": [], "y_axis_format": "SMART_NUMBER",
            "subheader": "Authorization events",
        }),
        # 2. Total $ authorized KPI
        chart("volume", "Total $ Authorized", "big_number_total", {
            "viz_type": "big_number_total", "metric": SUM_AMOUNT,
            "adhoc_filters": [], "y_axis_format": "$,.2s",
            "subheader": "Sum of transaction amounts",
        }),
        # 3. Decline rate KPI
        chart("decline", "Decline Rate", "big_number_total", {
            "viz_type": "big_number_total", "metric": DECLINE_RATE,
            "adhoc_filters": [], "y_axis_format": ".2f",
            "subheader": "% of authorizations declined",
        }),
        # 4. Authorization decision pie
        chart("decision", "Authorization Decisions", "pie", {
            "viz_type": "pie", "groupby": ["dfnse_edge_trans_decsn_typ_code"],
            "metric": COUNT_METRIC, "adhoc_filters": [], "row_limit": 10,
            "sort_by_metric": True, "show_legend": True,
            "label_type": "key_percent", "donut": True,
            "innerRadius": 40, "outerRadius": 75,
        }),
        # 5. Monthly transaction trend
        chart("trend", "Transactions Over Time", "echarts_timeseries_line", {
            "viz_type": "echarts_timeseries_line", "x_axis": "trans_dt",
            "time_grain_sqla": "P1M", "metrics": [COUNT_METRIC], "groupby": [],
            "adhoc_filters": [], "row_limit": 10000, "show_legend": False,
            "markerEnabled": True, "y_axis_format": "SMART_NUMBER",
            "x_axis_title": "Month", "y_axis_title": "Transactions",
        }),
        # 6. Volume by debit network
        chart("network", "Volume by Debit Network", "echarts_timeseries_bar", {
            "viz_type": "echarts_timeseries_bar", "x_axis": "trans_auth_ntwrk_id",
            "x_axis_force_categorical": True, "metrics": [COUNT_METRIC],
            "groupby": [], "adhoc_filters": [], "row_limit": 20,
            "orientation": "vertical", "order_desc": True,
            "timeseries_limit_metric": COUNT_METRIC,
            "x_axis_sort": "count", "x_axis_sort_asc": False,
            "show_legend": False, "y_axis_format": "SMART_NUMBER",
            "x_axis_title": "Debit Network", "y_axis_title": "Transactions",
        }),
        # 7. Transactions by entry type
        chart("entry", "Transactions by Entry Type", "echarts_timeseries_bar", {
            "viz_type": "echarts_timeseries_bar", "x_axis": "dcfm_drvd_trans_entry_typ_code",
            "x_axis_force_categorical": True, "metrics": [COUNT_METRIC],
            "groupby": [], "adhoc_filters": [], "row_limit": 20,
            "orientation": "horizontal", "order_desc": True,
            "timeseries_limit_metric": COUNT_METRIC,
            "x_axis_sort": "count", "x_axis_sort_asc": False,
            "show_legend": False, "y_axis_format": "SMART_NUMBER",
            "x_axis_title": "Entry Type Code", "y_axis_title": "Transactions",
        }),
        # 8. VAA risk score histogram
        chart("risk_hist", "VAA Advanced Auth Risk Score Distribution", "histogram_v2", {
            "viz_type": "histogram_v2", "column": "vaa_adv_auth_risk_scr",
            "groupby": [], "adhoc_filters": [], "row_limit": 5000000,
            "bins": 40, "normalize": False, "cumulative": False,
            "x_axis_title": "VAA Risk Score (0-999)", "y_axis_title": "Transactions",
            "x_axis_format": "SMART_NUMBER", "y_axis_format": "SMART_NUMBER",
        }),
    ]

    chart_ids = {k: cid for k, cid, _ in specs}
    chart_slices = {k: s for k, _, s in specs}

    dashboard_id = ensure_dashboard(api, DASHBOARD_TITLE, chart_ids, chart_slices)
    host = project.client._host if hasattr(project, "client") else "<host>"
    print(f"\nDashboard id: {dashboard_id}")
    print(f"URL: https://{host}/hopsworks-api/superset/superset/dashboard/{dashboard_id}/")


if __name__ == "__main__":
    main()
