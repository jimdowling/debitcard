"""
Build a Superset dashboard for debit card FRAUD analysis.

Joins raw authorizations (`trans_crd_authrztn` v1) to the labeled
`fraud_derived_features` v1 on trans_id, then charts fraud rate by
network / region / channel / merchant and risk-score separation
(fraud vs legit).

    python build_fraud_dashboard.py
"""
import json
import hopsworks

DASHBOARD_TITLE = "Debit Card Fraud Analysis"
DATASET_NAME = "trans_with_fraud_label"

# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
COUNT_METRIC = {
    "expressionType": "SQL", "sqlExpression": "COUNT(*)",
    "label": "count", "optionName": "metric_count", "hasCustomLabel": True,
}
FRAUD_RATE = {
    "expressionType": "SQL", "sqlExpression": "AVG(final_fraud_flag)",
    "label": "fraud_rate", "optionName": "metric_fraud_rate", "hasCustomLabel": True,
}
FRAUD_COUNT = {
    "expressionType": "SQL", "sqlExpression": "SUM(final_fraud_flag)",
    "label": "fraud_count", "optionName": "metric_fraud_count", "hasCustomLabel": True,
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


# Reusable categorical fraud-rate bar
def fraud_rate_bar(col, horizontal=False, limit=20):
    return {
        "viz_type": "echarts_timeseries_bar", "x_axis": col,
        "x_axis_force_categorical": True, "metrics": [FRAUD_RATE],
        "groupby": [], "adhoc_filters": [], "row_limit": limit,
        "orientation": "horizontal" if horizontal else "vertical",
        "order_desc": True, "timeseries_limit_metric": FRAUD_RATE,
        "x_axis_sort": "fraud_rate", "x_axis_sort_asc": False,
        "show_legend": False, "y_axis_format": ".2%"}


def main():
    project = hopsworks.login()
    api = project.get_superset_api()
    print(f"Project: {project.name} (id={project.id})")

    trino_db_id = find_trino_db_id(api)
    schema = f"{project.name.lower()}_featurestore"
    sql = (
        f"SELECT t.*, f.final_fraud_flag "
        f"FROM delta.{schema}.trans_crd_authrztn_1 t "
        f"JOIN delta.{schema}.fraud_derived_features_1 f "
        f"ON t.trans_id = f.trans_id"
    )
    dataset_id = ensure_dataset(api, trino_db_id, schema, DATASET_NAME, sql)
    print(f"Dataset id: {dataset_id}")

    def C(name, viz, params):
        return replace_chart(api, slice_name=name, viz_type=viz,
                             datasource_id=dataset_id, params=json.dumps(params))

    chart_ids = {}

    # --- Row 1: KPIs ---------------------------------------------------------
    chart_ids["kpi_rate"] = C(
        "Overall Fraud Rate", "big_number_total",
        {"viz_type": "big_number_total", "metric": FRAUD_RATE,
         "adhoc_filters": [], "y_axis_format": ".3%",
         "subheader": "share of fraud transactions"})

    chart_ids["kpi_fraud_cnt"] = C(
        "Fraud Transactions", "big_number_total",
        {"viz_type": "big_number_total", "metric": FRAUD_COUNT,
         "adhoc_filters": [], "y_axis_format": "SMART_NUMBER",
         "subheader": "labeled fraud count"})

    chart_ids["kpi_total"] = C(
        "Total Labeled Transactions", "big_number_total",
        {"viz_type": "big_number_total", "metric": COUNT_METRIC,
         "adhoc_filters": [], "y_axis_format": "SMART_NUMBER",
         "subheader": "with fraud label"})

    # --- Row 2: fraud rate over time ----------------------------------------
    chart_ids["rate_time"] = C(
        "Fraud Rate Over Time (daily)", "echarts_timeseries_line",
        {"viz_type": "echarts_timeseries_line", "x_axis": "trans_dt",
         "time_grain_sqla": "P1D", "metrics": [FRAUD_RATE], "groupby": [],
         "adhoc_filters": [], "row_limit": 10000, "show_legend": True,
         "markerEnabled": False, "y_axis_format": ".2%"})

    # --- Row 3: fraud rate by network + region ------------------------------
    chart_ids["rate_network"] = C(
        "Fraud Rate by Debit Network", "echarts_timeseries_bar",
        fraud_rate_bar("trans_auth_ntwrk_id"))
    chart_ids["rate_region"] = C(
        "Fraud Rate by Region", "echarts_timeseries_bar",
        fraud_rate_bar("auth_rgn_id"))

    # --- Row 4: fraud rate by entry type + decision -------------------------
    chart_ids["rate_entry"] = C(
        "Fraud Rate by Card Entry Type", "echarts_timeseries_bar",
        fraud_rate_bar("dcfm_drvd_trans_entry_typ_code"))
    chart_ids["rate_decision"] = C(
        "Fraud Rate by Auth Decision", "echarts_timeseries_bar",
        fraud_rate_bar("dfnse_edge_trans_decsn_typ_code"))

    # --- Row 5: risk-score separation (fraud vs legit) ----------------------
    chart_ids["falcon_split"] = C(
        "Falcon Score: Fraud vs Legit", "histogram_v2",
        {"viz_type": "histogram_v2", "column": "trans_curr_frd_falcon_scr",
         "groupby": ["final_fraud_flag"], "adhoc_filters": [],
         "row_limit": 50000, "bins": 30, "normalize": True,
         "x_axis_title": "Falcon score (0-999)", "y_axis_title": "Density",
         "x_axis_format": "SMART_NUMBER", "y_axis_format": "SMART_NUMBER"})

    chart_ids["vaa_split"] = C(
        "Visa Risk Score: Fraud vs Legit", "histogram_v2",
        {"viz_type": "histogram_v2", "column": "vaa_adv_auth_risk_scr",
         "groupby": ["final_fraud_flag"], "adhoc_filters": [],
         "row_limit": 50000, "bins": 30, "normalize": True,
         "x_axis_title": "VAA score (0-999)", "y_axis_title": "Density",
         "x_axis_format": "SMART_NUMBER", "y_axis_format": "SMART_NUMBER"})

    # --- Row 6: top MCC by fraud rate ---------------------------------------
    chart_ids["mcc_rate"] = C(
        "Top Merchant Categories by Fraud Rate", "echarts_timeseries_bar",
        fraud_rate_bar("mrch_ind_clsfcn_code", horizontal=True, limit=15))

    chart_slices = {
        "kpi_rate": "Overall Fraud Rate",
        "kpi_fraud_cnt": "Fraud Transactions",
        "kpi_total": "Total Labeled Transactions",
        "rate_time": "Fraud Rate Over Time (daily)",
        "rate_network": "Fraud Rate by Debit Network",
        "rate_region": "Fraud Rate by Region",
        "rate_entry": "Fraud Rate by Card Entry Type",
        "rate_decision": "Fraud Rate by Auth Decision",
        "falcon_split": "Falcon Score: Fraud vs Legit",
        "vaa_split": "Visa Risk Score: Fraud vs Legit",
        "mcc_rate": "Top Merchant Categories by Fraud Rate",
    }

    rows = [
        [("kpi_rate", 4, 30), ("kpi_fraud_cnt", 4, 30), ("kpi_total", 4, 30)],
        [("rate_time", 12, 50)],
        [("rate_network", 6, 50), ("rate_region", 6, 50)],
        [("rate_entry", 6, 50), ("rate_decision", 6, 50)],
        [("falcon_split", 6, 50), ("vaa_split", 6, 50)],
        [("mcc_rate", 12, 60)],
    ]

    dashboard_id = ensure_dashboard(
        api, DASHBOARD_TITLE, chart_ids, chart_slices, rows)

    host = "eu-west.cloud.hopsworks.ai"
    print(f"\nDONE. Dashboard id: {dashboard_id}")
    print(f"https://{host}/hopsworks-api/superset/superset/dashboard/{dashboard_id}/")


if __name__ == "__main__":
    main()
