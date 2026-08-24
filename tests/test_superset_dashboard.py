import json

import build_superset_dashboard as dashboard


class SupersetApiStub:
    def __init__(self, charts):
        self.charts = charts
        self.updated = []
        self.created = []

    def _request(self, method, path):
        assert method == "GET"
        assert path.startswith("/api/v1/chart/")
        return {"result": self.charts}

    def update_chart(self, chart_id, **values):
        self.updated.append((chart_id, values))

    def create_chart(self, **values):
        self.created.append(values)
        return {"id": 91}


def test_ensure_chart_updates_existing_chart_without_deleting_it():
    api = SupersetApiStub([{"id": 17, "slice_name": "Transactions Analyzed"}])
    params = {"viz_type": "big_number_total"}

    chart_id = dashboard.ensure_chart(
        api, 12, "Transactions Analyzed", "big_number_total", params
    )

    assert chart_id == 17
    assert not api.created
    assert api.updated == [
        (
            17,
            {
                "slice_name": "Transactions Analyzed",
                "viz_type": "big_number_total",
                "datasource_id": 12,
                "datasource_type": "table",
                "params": json.dumps(params),
            },
        )
    ]


def test_ensure_chart_creates_missing_chart():
    api = SupersetApiStub([])

    chart_id = dashboard.ensure_chart(
        api, 12, "Transactions Analyzed", "big_number_total", {}
    )

    assert chart_id == 91
    assert not api.updated
    assert api.created[0]["datasource_id"] == 12


def test_ensure_chart_does_not_take_over_same_name_on_another_dataset():
    api = SupersetApiStub(
        [{"id": 17, "slice_name": "Transactions Analyzed", "datasource_id": 99}]
    )

    chart_id = dashboard.ensure_chart(
        api, 12, "Transactions Analyzed", "big_number_total", {}
    )

    assert chart_id == 91
    assert not api.updated
    assert api.created[0]["datasource_id"] == 12
