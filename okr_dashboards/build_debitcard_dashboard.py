"""
Build a Superset dashboard for debit card transactions.

Charts the `trans_crd_authrztn` v1 feature group (raw authorization records)
into an overview dashboard: volume/amount KPIs, time-series, network/region/
channel breakdowns, decision mix, and risk-score distributions.

Run order is independent of the OKR dashboards. Just:
    python build_debitcard_dashboard.py
"""
import json
import hopsworks

FG_NAME, FG_VERSION = "trans_crd_authrztn", 1
DASHBOARD_TITLE = "Debit Card Transactions Overview"

# ----------------------------------------------------------------------------
# Metric / filter building blocks
# ----------------------------------------------------------------------------
COUNT_METRIC = {
    "expressionType": "SQL", "sqlExpression": "COUNT(*)",
    "label": "count", "optionName": "metric_count", "hasCustomLabel": True,
}
SUM_AMOUNT = {
    "expressionType": "SIMPLE",
    "column": {"column_name": "trans_amt", "type": "DOUBLE"},
    "aggregate": "SUM", "label": "total_amount",
    "optionName": "metric_sum_amount", "hasCustomLabel": True,
}
AVG_VAA = {
    "expressionType": "SIMPLE",
    "column": {"column_name": "vaa_adv_auth_risk_scr", "type": "DOUBLE"},
    "aggregate": "AVG", "label": "avg_vaa_score",
    "optionName": "metric_avg_vaa", "hasCustomLabel": True,
}
AVG_FALCON = {
    "expressionType": "SIMPLE",
    "column": {"column_name": "trans_curr_frd_falcon_scr", "type": "BIGINT"},
    "aggregate": "AVG", "label": "avg_falcon_score",
    "optionName": "metric_avg_falcon", "hasCustomLabel": True,
}


# ----------------------------------------------------------------------------
# Generic Superset helpers
# ----------------------------------------------------------------------------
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


def build_position_json(chart_ids, chart_slices, title, rows):
    """rows: list of [(key, width, height), ...] — each inner list is one ROW."""
    layout = {
        "DASHBOARD_VERSION_KEY": "v2",
        "ROOT_ID": {"type": "ROOT", "id": "ROOT_ID", "children": ["GRID_ID"]},
        "GRID_ID": {"type": "GRID", "id": "GRID_ID", "children": [],
                    "parents": ["ROOT_ID"]},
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

    for ri, cells in enumerate(rows):
        row_id = f"ROW-{ri}"
        children = [chart(k, w, h) for (k, w, h) in cells]
        layout[row_id] = {
            "type": "ROW", "id": row_id, "children": children,
            "parents": ["ROOT_ID", "GRID_ID"],
            "meta": {"background": "BACKGROUND_TRANSPARENT"},
        }
        for c in children:
            layout[c]["parents"] = ["ROOT_ID", "GRID_ID", row_id]
        layout["GRID_ID"]["children"].append(row_id)

    return json.dumps(layout)


def ensure_dashboard(api, title, chart_ids, chart_slices, rows):
    position_json = build_position_json(chart_ids, chart_slices, title, rows)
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


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    project = hopsworks.login()
    api = project.get_superset_api()
    print(f"Project: {project.name} (id={project.id})")

    trino_db_id = find_trino_db_id(api)
    schema = f"{project.name.lower()}_featurestore"
    sql = f"SELECT * FROM delta.{schema}.{FG_NAME}_{FG_VERSION}"
    dataset_id = ensure_dataset(api, trino_db_id, schema, FG_NAME, sql)
    print(f"Dataset id: {dataset_id}")

    def C(name, viz, params):
        return replace_chart(api, slice_name=name, viz_type=viz,
                             datasource_id=dataset_id, params=json.dumps(params))

    chart_ids = {}

    # --- Row 1: KPIs ---------------------------------------------------------
    chart_ids["kpi_count"] = C(
        "Total Transactions", "big_number_total",
        {"viz_type": "big_number_total", "metric": COUNT_METRIC,
         "adhoc_filters": [], "y_axis_format": "SMART_NUMBER",
         "subheader": "authorization records"})

    chart_ids["kpi_amount"] = C(
        "Total Authorized Amount", "big_number_total",
        {"viz_type": "big_number_total", "metric": SUM_AMOUNT,
         "adhoc_filters": [], "y_axis_format": "$,.2s",
         "subheader": "sum of trans_amt (USD)"})

    chart_ids["kpi_vaa"] = C(
        "Avg Visa Risk Score", "big_number_total",
        {"viz_type": "big_number_total", "metric": AVG_VAA,
         "adhoc_filters": [], "y_axis_format": ",.1f",
         "subheader": "VAA score (0-999)"})

    chart_ids["kpi_falcon"] = C(
        "Avg Falcon Fraud Score", "big_number_total",
        {"viz_type": "big_number_total", "metric": AVG_FALCON,
         "adhoc_filters": [], "y_axis_format": ",.1f",
         "subheader": "Falcon score (0-999)"})

    # --- Row 2: time series --------------------------------------------------
    chart_ids["ts_daily"] = C(
        "Transactions Over Time (daily)", "echarts_timeseries_line",
        {"viz_type": "echarts_timeseries_line", "x_axis": "trans_dt",
         "time_grain_sqla": "P1D", "metrics": [COUNT_METRIC], "groupby": [],
         "adhoc_filters": [], "row_limit": 10000, "show_legend": True,
         "markerEnabled": False, "y_axis_format": "SMART_NUMBER"})

    # --- Row 3: network + decision ------------------------------------------
    chart_ids["by_network"] = C(
        "Transactions by Debit Network", "echarts_timeseries_bar",
        {"viz_type": "echarts_timeseries_bar", "x_axis": "trans_auth_ntwrk_id",
         "x_axis_force_categorical": True, "metrics": [COUNT_METRIC],
         "groupby": [], "adhoc_filters": [], "row_limit": 20,
         "orientation": "vertical", "order_desc": True,
         "timeseries_limit_metric": COUNT_METRIC, "x_axis_sort": "count",
         "x_axis_sort_asc": False, "show_legend": False,
         "y_axis_format": "SMART_NUMBER"})

    chart_ids["decision"] = C(
        "Authorization Decision Mix", "pie",
        {"viz_type": "pie", "groupby": ["dfnse_edge_trans_decsn_typ_code"],
         "metric": COUNT_METRIC, "adhoc_filters": [], "row_limit": 10,
         "sort_by_metric": True, "show_legend": True,
         "label_type": "key_percent", "donut": True,
         "innerRadius": 40, "outerRadius": 70})

    # --- Row 4: amount + falcon distributions -------------------------------
    chart_ids["amt_hist"] = C(
        "Transaction Amount Distribution", "histogram_v2",
        {"viz_type": "histogram_v2", "column": "trans_amt", "groupby": [],
         "adhoc_filters": [{"expressionType": "SQL",
                            "sqlExpression": "trans_amt <= 2000",
                            "clause": "WHERE"}],
         "row_limit": 50000, "bins": 30, "x_axis_title": "Amount (USD, <= $2000)",
         "y_axis_title": "Transactions", "x_axis_format": "$,.0f",
         "y_axis_format": "SMART_NUMBER"})

    chart_ids["falcon_hist"] = C(
        "Falcon Fraud Score Distribution", "histogram_v2",
        {"viz_type": "histogram_v2", "column": "trans_curr_frd_falcon_scr",
         "groupby": [], "adhoc_filters": [], "row_limit": 50000, "bins": 30,
         "x_axis_title": "Falcon score (0-999)", "y_axis_title": "Transactions",
         "x_axis_format": "SMART_NUMBER", "y_axis_format": "SMART_NUMBER"})

    # --- Row 5: region + entry type -----------------------------------------
    chart_ids["by_region"] = C(
        "Transactions by Region", "echarts_timeseries_bar",
        {"viz_type": "echarts_timeseries_bar", "x_axis": "auth_rgn_id",
         "x_axis_force_categorical": True, "metrics": [COUNT_METRIC],
         "groupby": [], "adhoc_filters": [], "row_limit": 20,
         "orientation": "vertical", "order_desc": True,
         "timeseries_limit_metric": COUNT_METRIC, "x_axis_sort": "count",
         "x_axis_sort_asc": False, "show_legend": False,
         "y_axis_format": "SMART_NUMBER"})

    chart_ids["entry_type"] = C(
        "Card Entry Type Mix", "pie",
        {"viz_type": "pie", "groupby": ["dcfm_drvd_trans_entry_typ_code"],
         "metric": COUNT_METRIC, "adhoc_filters": [], "row_limit": 20,
         "sort_by_metric": True, "show_legend": True,
         "label_type": "key_percent", "donut": True,
         "innerRadius": 40, "outerRadius": 70})

    # --- Row 6: top merchant categories -------------------------------------
    chart_ids["top_mcc"] = C(
        "Top Merchant Categories (MCC)", "echarts_timeseries_bar",
        {"viz_type": "echarts_timeseries_bar", "x_axis": "mrch_ind_clsfcn_code",
         "x_axis_force_categorical": True, "metrics": [COUNT_METRIC],
         "groupby": [], "adhoc_filters": [], "row_limit": 15,
         "orientation": "horizontal", "order_desc": True,
         "timeseries_limit_metric": COUNT_METRIC, "x_axis_sort": "count",
         "x_axis_sort_asc": False, "show_legend": False,
         "y_axis_format": "SMART_NUMBER"})

    chart_slices = {
        "kpi_count": "Total Transactions",
        "kpi_amount": "Total Authorized Amount",
        "kpi_vaa": "Avg Visa Risk Score",
        "kpi_falcon": "Avg Falcon Fraud Score",
        "ts_daily": "Transactions Over Time (daily)",
        "by_network": "Transactions by Debit Network",
        "decision": "Authorization Decision Mix",
        "amt_hist": "Transaction Amount Distribution",
        "falcon_hist": "Falcon Fraud Score Distribution",
        "by_region": "Transactions by Region",
        "entry_type": "Card Entry Type Mix",
        "top_mcc": "Top Merchant Categories (MCC)",
    }

    rows = [
        [("kpi_count", 3, 30), ("kpi_amount", 3, 30),
         ("kpi_vaa", 3, 30), ("kpi_falcon", 3, 30)],
        [("ts_daily", 12, 50)],
        [("by_network", 6, 50), ("decision", 6, 50)],
        [("amt_hist", 6, 50), ("falcon_hist", 6, 50)],
        [("by_region", 6, 50), ("entry_type", 6, 50)],
        [("top_mcc", 12, 60)],
    ]

    dashboard_id = ensure_dashboard(
        api, DASHBOARD_TITLE, chart_ids, chart_slices, rows)

    host = "eu-west.cloud.hopsworks.ai"
    print(f"\nDONE. Dashboard id: {dashboard_id}")
    print(f"https://{host}/hopsworks-api/superset/superset/dashboard/{dashboard_id}/")


if __name__ == "__main__":
    main()
