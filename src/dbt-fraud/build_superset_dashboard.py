"""Create an idempotent Superset dashboard for dbt batch fraud features."""

import json

import hopsworks

FG_NAME = "dbt_batch_fraud_features"
FG_VERSION = 1
DASHBOARD_TITLE = "Debit Card Batch Fraud Analytics"

COUNT_DAYS = {
    "expressionType": "SQL",
    "sqlExpression": "COUNT(*)",
    "label": "card_days",
    "optionName": "metric_card_days",
    "hasCustomLabel": True,
}
SUM_TRANSACTIONS = {
    "expressionType": "SQL",
    "sqlExpression": "SUM(txn_count)",
    "label": "transactions",
    "optionName": "metric_transactions",
    "hasCustomLabel": True,
}
HIGH_RISK_RATE = {
    "expressionType": "SQL",
    "sqlExpression": "100.0 * SUM(high_risk_count) / NULLIF(SUM(txn_count), 0)",
    "label": "high_risk_pct",
    "optionName": "metric_high_risk",
    "hasCustomLabel": True,
}


def list_all(api, resource):
    items = []
    page = 0
    while True:
        response = api._request(
            "GET", f"/api/v1/{resource}/?q=(page:{page},page_size:100)"
        )
        batch = response.get("result", [])
        items.extend(batch)
        if len(batch) < 100:
            return items
        page += 1


def find_trino_database(api):
    for database in api.list_databases()["result"]:
        if "trino" in database.get("database_name", "").lower():
            return database["id"]
    raise RuntimeError("No Trino database connection is available in Superset")


def ensure_dataset(api, database_id, schema):
    for dataset in list_all(api, "dataset"):
        if dataset.get("table_name") == FG_NAME and dataset.get("schema") == schema:
            return dataset["id"]
    sql = f'SELECT * FROM delta."{schema}"."{FG_NAME}_{FG_VERSION}"'
    return api.create_dataset(
        database_id=database_id,
        table_name=FG_NAME,
        schema=schema,
        sql=sql,
    )["id"]


def ensure_chart(api, dataset_id, name, viz_type, params):
    for chart in list_all(api, "chart"):
        chart_dataset_id = chart.get("datasource_id")
        same_dataset = chart_dataset_id is None or chart_dataset_id == dataset_id
        if chart.get("slice_name") == name and same_dataset:
            api.update_chart(
                chart["id"],
                slice_name=name,
                viz_type=viz_type,
                datasource_id=dataset_id,
                datasource_type="table",
                params=json.dumps(params),
            )
            return chart["id"]
    return api.create_chart(
        slice_name=name,
        viz_type=viz_type,
        datasource_id=dataset_id,
        params=json.dumps(params),
    )["id"]


def position_json(charts):
    layout = {
        "DASHBOARD_VERSION_KEY": "v2",
        "ROOT_ID": {"type": "ROOT", "id": "ROOT_ID", "children": ["GRID_ID"]},
        "GRID_ID": {
            "type": "GRID",
            "id": "GRID_ID",
            "children": [],
            "parents": ["ROOT_ID"],
        },
        "HEADER_ID": {
            "id": "HEADER_ID",
            "type": "HEADER",
            "meta": {"text": DASHBOARD_TITLE},
        },
    }
    rows = [
        ("ROW-1", [("card_days", 4, 36), ("transactions", 4, 36), ("risk_rate", 4, 36)]),
        ("ROW-2", [("trend", 7, 52), ("declines", 5, 52)]),
        ("ROW-3", [("risk_cards", 7, 58), ("amounts", 5, 58)]),
    ]
    for row_id, entries in rows:
        children = []
        for key, width, height in entries:
            chart_id, name = charts[key]
            node_id = f"CHART-{key}"
            children.append(node_id)
            layout[node_id] = {
                "type": "CHART",
                "id": node_id,
                "children": [],
                "parents": ["ROOT_ID", "GRID_ID", row_id],
                "meta": {
                    "width": width,
                    "height": height,
                    "chartId": chart_id,
                    "sliceName": name,
                },
            }
        layout[row_id] = {
            "type": "ROW",
            "id": row_id,
            "children": children,
            "parents": ["ROOT_ID", "GRID_ID"],
            "meta": {"background": "BACKGROUND_TRANSPARENT"},
        }
        layout["GRID_ID"]["children"].append(row_id)
    return json.dumps(layout)


def ensure_dashboard(api, charts):
    dashboard_id = next(
        (
            dashboard["id"]
            for dashboard in list_all(api, "dashboard")
            if dashboard.get("dashboard_title") == DASHBOARD_TITLE
        ),
        None,
    )
    layout = position_json(charts)
    if dashboard_id is None:
        dashboard_id = api.create_dashboard(
            dashboard_title=DASHBOARD_TITLE,
            published=True,
            position_json=layout,
        )["id"]
    else:
        api.update_dashboard(
            dashboard_id,
            dashboard_title=DASHBOARD_TITLE,
            published=True,
            position_json=layout,
        )
    for chart_id, _ in charts.values():
        api.update_chart(chart_id, dashboards=[dashboard_id])
    return dashboard_id


def main():
    project = hopsworks.login()
    api = project.get_superset_api()
    schema = f"{project.name}_featurestore"
    dataset_id = ensure_dataset(api, find_trino_database(api), schema)

    specs = {
        "card_days": (
            "Card-days Analyzed",
            "big_number_total",
            {
                "viz_type": "big_number_total",
                "metric": COUNT_DAYS,
                "adhoc_filters": [],
                "y_axis_format": "SMART_NUMBER",
            },
        ),
        "transactions": (
            "Transactions Analyzed",
            "big_number_total",
            {
                "viz_type": "big_number_total",
                "metric": SUM_TRANSACTIONS,
                "adhoc_filters": [],
                "y_axis_format": "SMART_NUMBER",
            },
        ),
        "risk_rate": (
            "High-risk Transaction Rate",
            "big_number_total",
            {
                "viz_type": "big_number_total",
                "metric": HIGH_RISK_RATE,
                "adhoc_filters": [],
                "y_axis_format": ".2f",
            },
        ),
        "trend": (
            "Daily Transaction Volume",
            "echarts_timeseries_line",
            {
                "viz_type": "echarts_timeseries_line",
                "x_axis": "feature_ts",
                "time_grain_sqla": "P1D",
                "metrics": [SUM_TRANSACTIONS],
                "groupby": [],
                "adhoc_filters": [],
                "row_limit": 10000,
                "show_legend": False,
                "y_axis_format": "SMART_NUMBER",
            },
        ),
        "declines": (
            "Decline Ratio Distribution",
            "histogram_v2",
            {
                "viz_type": "histogram_v2",
                "column": "decline_ratio",
                "groupby": [],
                "adhoc_filters": [],
                "row_limit": 1000000,
                "bins": 30,
                "normalize": False,
                "cumulative": False,
            },
        ),
        "risk_cards": (
            "Cards with Highest 30-day Fraud Count",
            "table",
            {
                "viz_type": "table",
                "query_mode": "aggregate",
                "groupby": ["crd_num"],
                "metrics": [
                    {
                        "expressionType": "SQL",
                        "sqlExpression": "MAX(fraud_count_30_active_days)",
                        "label": "fraud_count_30d",
                        "optionName": "metric_fraud_count",
                        "hasCustomLabel": True,
                    },
                    {
                        "expressionType": "SQL",
                        "sqlExpression": "MAX(amount_to_30_active_day_avg)",
                        "label": "amount_vs_30d_avg",
                        "optionName": "metric_amount_ratio",
                        "hasCustomLabel": True,
                    },
                ],
                "adhoc_filters": [],
                "row_limit": 25,
                "order_desc": True,
            },
        ),
        "amounts": (
            "Daily Amount Distribution",
            "histogram_v2",
            {
                "viz_type": "histogram_v2",
                "column": "total_amount",
                "groupby": [],
                "adhoc_filters": [],
                "row_limit": 1000000,
                "bins": 40,
                "normalize": False,
                "cumulative": False,
            },
        ),
    }

    charts = {}
    for key, (name, viz_type, params) in specs.items():
        charts[key] = (
            ensure_chart(api, dataset_id, name, viz_type, params),
            name,
        )
    dashboard_id = ensure_dashboard(api, charts)
    print(f"Dashboard {dashboard_id}: {DASHBOARD_TITLE}")


if __name__ == "__main__":
    main()
