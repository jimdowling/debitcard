"""
Build a Superset dashboard for the `trans_crd_authrztn` feature group.
Mirrors the Streamlit dashboard: KPIs, categorical breakdowns, risk-score
distributions, time series, box plots, a correlation-style heatmap, and tables.
Idempotent — safe to re-run.
"""
import json
import hopsworks

PROJECT_NAME = "pnc"
FG_NAME, FG_VERSION = "trans_crd_authrztn", 1
DASH_TITLE = "Credit Card Authorization Overview"

# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
COUNT_METRIC = {
    "expressionType": "SQL", "sqlExpression": "COUNT(*)",
    "label": "count", "optionName": "metric_count", "hasCustomLabel": True,
}
SUM_AMOUNT = {
    "expressionType": "SIMPLE",
    "column": {"column_name": "trans_amt", "type": "DOUBLE"},
    "aggregate": "SUM", "label": "total_amount",
    "optionName": "metric_sum_amt", "hasCustomLabel": True,
}
AVG_FALCON = {
    "expressionType": "SIMPLE",
    "column": {"column_name": "trans_curr_frd_falcon_scr", "type": "INTEGER"},
    "aggregate": "AVG", "label": "avg_falcon",
    "optionName": "metric_avg_falcon", "hasCustomLabel": True,
}
HIGH_RISK_PCT = {
    "expressionType": "SQL",
    "sqlExpression": "100.0 * AVG(CASE WHEN trans_curr_frd_falcon_scr >= 500 THEN 1 ELSE 0 END)",
    "label": "high_risk_pct", "optionName": "metric_hr_pct", "hasCustomLabel": True,
}


# --------------------------------------------------------------------------- #
# Generic helpers (from the hops-superset skill)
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


# --------------------------------------------------------------------------- #
# Param builders
# --------------------------------------------------------------------------- #
def p_bignum(metric, fmt="SMART_NUMBER", subheader=""):
    return json.dumps({
        "viz_type": "big_number_total", "metric": metric,
        "adhoc_filters": [], "y_axis_format": fmt, "subheader": subheader,
    })


def p_cat_bar(x_axis, metric=COUNT_METRIC, limit=20, horizontal=False):
    return json.dumps({
        "viz_type": "echarts_timeseries_bar",
        "x_axis": x_axis, "x_axis_force_categorical": True,
        "metrics": [metric], "groupby": [], "adhoc_filters": [],
        "row_limit": limit,
        "orientation": "horizontal" if horizontal else "vertical",
        "order_desc": True, "timeseries_limit_metric": metric,
        "x_axis_sort": metric["label"], "x_axis_sort_asc": False,
        "show_legend": False, "y_axis_format": "SMART_NUMBER",
    })


def p_pie(groupby, metric=COUNT_METRIC, limit=10):
    return json.dumps({
        "viz_type": "pie", "groupby": [groupby], "metric": metric,
        "adhoc_filters": [], "row_limit": limit, "sort_by_metric": True,
        "show_legend": True, "label_type": "key_percent", "donut": True,
        "innerRadius": 40, "outerRadius": 70,
    })


def p_hist(column, bins=40, title="Value"):
    return json.dumps({
        "viz_type": "histogram_v2", "column": column, "groupby": [],
        "adhoc_filters": [], "row_limit": 200000, "bins": bins,
        "x_axis_title": title, "y_axis_title": "Authorizations",
        "x_axis_format": "SMART_NUMBER", "y_axis_format": "SMART_NUMBER",
    })


def p_line(x_axis, grain, metrics, groupby=None):
    return json.dumps({
        "viz_type": "echarts_timeseries_line", "x_axis": x_axis,
        "time_grain_sqla": grain, "metrics": metrics, "groupby": groupby or [],
        "adhoc_filters": [], "row_limit": 100000, "show_legend": bool(groupby),
        "markerEnabled": False, "y_axis_format": "SMART_NUMBER",
    })


def p_box(x_axis, metric=SUM_AMOUNT):
    return json.dumps({
        "viz_type": "box_plot", "x_axis": x_axis,
        "x_axis_force_categorical": True, "metrics": [metric], "groupby": [],
        "adhoc_filters": [], "row_limit": 100000, "whiskerOptions": "Tukey",
    })


def p_heatmap(x_axis, y_axis, metric=COUNT_METRIC):
    return json.dumps({
        "viz_type": "heatmap_v2", "x_axis": x_axis, "groupby": y_axis,
        "metric": metric, "adhoc_filters": [], "row_limit": 10000,
        "normalize_across": "heatmap", "linear_color_scheme": "schemeGreens",
    })


def p_table(groupby, metrics, limit=20, sort_label="total_amount"):
    return json.dumps({
        "viz_type": "table", "query_mode": "aggregate", "groupby": groupby,
        "metrics": metrics, "adhoc_filters": [], "row_limit": limit,
        "order_by_cols": [json.dumps([sort_label, False])],
        "show_cell_bars": True, "table_timestamp_format": "smart_date",
    })


# --------------------------------------------------------------------------- #
# Dashboard layout
# --------------------------------------------------------------------------- #
def build_position_json(ids, slices, title):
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
                     "chartId": ids[key], "sliceName": slices[key]},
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

    # KPI row
    row("ROW-1", [chart("kpi_cnt", 3, 30), chart("kpi_vol", 3, 30),
                  chart("kpi_avgf", 3, 30), chart("kpi_hr", 3, 30)])
    # Time series
    row("ROW-2", [chart("ts_daily", 12, 45)])
    # Categorical bars
    row("ROW-3", [chart("by_network", 6, 50), chart("by_region", 6, 50)])
    row("ROW-4", [chart("by_decision", 4, 50), chart("decision_pie", 4, 50),
                  chart("by_entry", 4, 50)])
    # Risk distributions
    row("ROW-5", [chart("hist_amt", 4, 50), chart("hist_falcon", 4, 50),
                  chart("hist_visa", 4, 50)])
    # Box + heatmap
    row("ROW-6", [chart("box_amt_net", 6, 50), chart("heat_reg_dec", 6, 50)])
    # Tables
    row("ROW-7", [chart("top_merchants", 6, 55), chart("top_mcc", 6, 55)])
    return json.dumps(layout)


def ensure_dashboard(api, title, ids, slices):
    position_json = build_position_json(ids, slices, title)
    did = next((d["id"] for d in list_all(api, "dashboard")
                if d.get("dashboard_title") == title), None)
    if did is None:
        did = api.create_dashboard(
            dashboard_title=title, published=True, position_json=position_json,
        )["id"]
    else:
        api.update_dashboard(did, dashboard_title=title, published=True,
                             position_json=position_json)
    for cid in ids.values():
        api.update_chart(cid, dashboards=[did])
    return did


# --------------------------------------------------------------------------- #
def main():
    project = hopsworks.login()
    api = project.get_superset_api()

    trino_db_id = find_trino_db_id(api)
    schema = f"{PROJECT_NAME}_featurestore"
    sql = f"SELECT * FROM delta.{schema}.{FG_NAME}_{FG_VERSION}"
    dataset_id = ensure_dataset(api, trino_db_id, schema, FG_NAME, sql)
    print("dataset_id:", dataset_id)

    def C(slice_name, viz_type, params):
        return replace_chart(api, slice_name=slice_name, viz_type=viz_type,
                             datasource_id=dataset_id, params=params)

    ids = {
        "kpi_cnt":  C("Total Authorizations", "big_number_total",
                      p_bignum(COUNT_METRIC, subheader="authorizations")),
        "kpi_vol":  C("Total Volume (USD)", "big_number_total",
                      p_bignum(SUM_AMOUNT, fmt="$,.0f", subheader="total $ volume")),
        "kpi_avgf": C("Avg Falcon Fraud Score", "big_number_total",
                      p_bignum(AVG_FALCON, fmt=",.0f", subheader="avg Falcon score")),
        "kpi_hr":   C("High-Risk % (Falcon ≥ 500)", "big_number_total",
                      p_bignum(HIGH_RISK_PCT, fmt=",.2f", subheader="% high-risk")),

        "ts_daily": C("Authorizations Over Time", "echarts_timeseries_line",
                      p_line("trans_dt", "P1D", [COUNT_METRIC])),

        "by_network":  C("Authorizations by Debit Network", "echarts_timeseries_bar",
                         p_cat_bar("trans_auth_ntwrk_id")),
        "by_region":   C("Authorizations by Region", "echarts_timeseries_bar",
                         p_cat_bar("auth_rgn_id")),
        "by_decision": C("Authorizations by Decision", "echarts_timeseries_bar",
                         p_cat_bar("dfnse_edge_trans_decsn_typ_code")),
        "decision_pie": C("Decision Mix", "pie",
                          p_pie("dfnse_edge_trans_decsn_typ_code")),
        "by_entry":    C("Authorizations by Entry Type", "echarts_timeseries_bar",
                         p_cat_bar("dcfm_drvd_trans_entry_typ_code")),

        "hist_amt":    C("Transaction Amount Distribution", "histogram_v2",
                         p_hist("trans_amt", bins=50, title="Amount (USD)")),
        "hist_falcon": C("Falcon Fraud Score Distribution", "histogram_v2",
                         p_hist("trans_curr_frd_falcon_scr", bins=50,
                                title="Falcon score")),
        "hist_visa":   C("Visa Auth Risk Score Distribution", "histogram_v2",
                         p_hist("vaa_adv_auth_risk_scr", bins=50,
                                title="Visa risk score")),

        "box_amt_net": C("Amount Spread by Network", "box_plot",
                         p_box("trans_auth_ntwrk_id")),
        "heat_reg_dec": C("Region vs Decision Heatmap", "heatmap_v2",
                          p_heatmap("auth_rgn_id", "dfnse_edge_trans_decsn_typ_code")),

        "top_merchants": C("Top Merchants by Volume", "table",
                           p_table(["trans_mrch_nm"], [SUM_AMOUNT, COUNT_METRIC])),
        "top_mcc":       C("Top Merchant Categories (MCC)", "table",
                           p_table(["mrch_ind_clsfcn_code"], [COUNT_METRIC, SUM_AMOUNT],
                                   sort_label="count")),
    }
    slices = {
        "kpi_cnt": "Total Authorizations", "kpi_vol": "Total Volume (USD)",
        "kpi_avgf": "Avg Falcon Fraud Score", "kpi_hr": "High-Risk % (Falcon ≥ 500)",
        "ts_daily": "Authorizations Over Time",
        "by_network": "Authorizations by Debit Network",
        "by_region": "Authorizations by Region",
        "by_decision": "Authorizations by Decision",
        "decision_pie": "Decision Mix",
        "by_entry": "Authorizations by Entry Type",
        "hist_amt": "Transaction Amount Distribution",
        "hist_falcon": "Falcon Fraud Score Distribution",
        "hist_visa": "Visa Auth Risk Score Distribution",
        "box_amt_net": "Amount Spread by Network",
        "heat_reg_dec": "Region vs Decision Heatmap",
        "top_merchants": "Top Merchants by Volume",
        "top_mcc": "Top Merchant Categories (MCC)",
    }

    did = ensure_dashboard(api, DASH_TITLE, ids, slices)
    host = api._request("GET", "/api/v1/me/").get("result", {}) and ""
    print("dashboard_id:", did)
    print(f"Dashboard URL: https://hopsworks.ai.local/hopsworks-api/superset/superset/dashboard/{did}/")


if __name__ == "__main__":
    main()
