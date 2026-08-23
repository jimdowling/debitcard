import json
from pathlib import Path

import dbt_run_graph

MODEL_ID = "model.debitcard_fraud.dbt_batch_fraud_features"
TEST_ID = "test.debitcard_fraud.not_null_dbt_batch_fraud_features_crd_num.4c1a"
SOURCE_ID = "source.debitcard_fraud.debitcard.transactions"
UNSELECTED_ID = "model.debitcard_fraud.unrelated_model"


def make_manifest():
    return {
        "metadata": {
            "project_name": "debitcard_fraud",
            "adapter_type": "trino",
            "dbt_version": "1.11.13",
            "generated_at": "2026-08-23T10:00:00Z",
            "invocation_id": "inv-1",
        },
        "nodes": {
            MODEL_ID: {
                "unique_id": MODEL_ID,
                "resource_type": "model",
                "name": "dbt_batch_fraud_features",
                "config": {"materialized": "ephemeral"},
                "schema": "fraud_featurestore",
                "original_file_path": "models/dbt_batch_fraud_features.sql",
                "description": "Daily card-level fraud features.",
                "compiled_code": "select 1 as batch_feature_id",
            },
            TEST_ID: {
                "unique_id": TEST_ID,
                "resource_type": "test",
                "name": "not_null_dbt_batch_fraud_features_crd_num",
                "config": {"materialized": "test"},
                "schema": "fraud_featurestore_dbt_test__audit",
                "original_file_path": "models/schema.yml",
                "column_name": "crd_num",
                "test_metadata": {"name": "not_null"},
                "attached_node": MODEL_ID,
            },
            UNSELECTED_ID: {
                "unique_id": UNSELECTED_ID,
                "resource_type": "model",
                "name": "unrelated_model",
                "config": {"materialized": "view"},
                "original_file_path": "models/unrelated_model.sql",
            },
        },
        "sources": {
            SOURCE_ID: {
                "unique_id": SOURCE_ID,
                "resource_type": "source",
                "name": "transactions",
                "source_name": "debitcard",
                "schema": "fraud_featurestore",
                "original_file_path": "models/sources.yml",
                "relation_name": '"delta"."fraud_featurestore"."trans_crd_authrztn_1"',
            },
        },
        "parent_map": {
            MODEL_ID: [SOURCE_ID],
            TEST_ID: [MODEL_ID],
            SOURCE_ID: [],
            UNSELECTED_ID: [],
        },
    }


def make_run_results(status="pass"):
    return {
        "metadata": {
            "dbt_version": "1.11.13",
            "generated_at": "2026-08-23T10:00:05Z",
            "invocation_id": "inv-1",
        },
        "elapsed_time": 4.2,
        "results": [
            {
                "unique_id": TEST_ID,
                "status": status,
                "execution_time": 0.41,
                "message": None if status == "pass" else "Got 3 results",
                "failures": 0 if status == "pass" else 3,
                "adapter_response": {"rows_affected": 1},
                "timing": [
                    {
                        "name": "execute",
                        "started_at": "2026-08-23T10:00:04Z",
                        "completed_at": "2026-08-23T10:00:05Z",
                    }
                ],
            }
        ],
    }


def write_artifacts(tmp_path, run_results):
    (tmp_path / "manifest.json").write_text(json.dumps(make_manifest()))
    (tmp_path / "run_results.json").write_text(json.dumps(run_results))
    return tmp_path


def test_graph_joins_manifest_and_run_results_on_unique_id(tmp_path):
    graph = dbt_run_graph.build_run_graph(write_artifacts(tmp_path, make_run_results()))

    by_id = {node["id"]: node for node in graph["nodes"]}
    assert by_id[TEST_ID]["status"] == "pass"
    assert by_id[TEST_ID]["executed"] is True
    assert by_id[TEST_ID]["execution_time"] == 0.41
    assert by_id[TEST_ID]["detail"]["column"] == "crd_num"
    assert by_id[MODEL_ID]["status"] == "not_run"
    assert by_id[MODEL_ID]["detail"]["compiled_sql"] == "select 1 as batch_feature_id"


def test_graph_shows_executed_nodes_and_their_lineage_only(tmp_path):
    graph = dbt_run_graph.build_run_graph(write_artifacts(tmp_path, make_run_results()))

    ids = {node["id"] for node in graph["nodes"]}
    assert ids == {MODEL_ID, TEST_ID, SOURCE_ID}
    assert {(e["source"], e["target"], e["kind"]) for e in graph["edges"]} == {
        (SOURCE_ID, MODEL_ID, "flow"),
        (MODEL_ID, TEST_ID, "test"),
    }


def test_runtime_error_status_normalizes_to_error(tmp_path):
    graph = dbt_run_graph.build_run_graph(
        write_artifacts(tmp_path, make_run_results(status="runtime error"))
    )

    by_id = {node["id"]: node for node in graph["nodes"]}
    assert by_id[TEST_ID]["status"] == "error"
    assert graph["meta"]["counts"]["error"] == 1


def test_external_node_appends_to_graph_with_edges(tmp_path):
    external = {
        "id": "external.hopsworks.fg",
        "label": "feature group v1",
        "status": "success",
        "execution_time": 12.0,
        "depends_on": [MODEL_ID],
        "detail": {"rows_affected": 1000},
    }
    graph = dbt_run_graph.build_run_graph(
        write_artifacts(tmp_path, make_run_results()), external_nodes=[external]
    )

    by_id = {node["id"]: node for node in graph["nodes"]}
    assert by_id["external.hopsworks.fg"]["kind"] == "external"
    assert by_id["external.hopsworks.fg"]["detail"]["resource_type"] == "external step"
    assert {"source": MODEL_ID, "target": "external.hopsworks.fg", "kind": "external"} in graph["edges"]


def test_write_execution_graph_emits_json_and_self_contained_html(tmp_path):
    write_artifacts(tmp_path, make_run_results())

    out = dbt_run_graph.write_execution_graph(tmp_path, title="fraud run")

    stable = json.loads((tmp_path / dbt_run_graph.RUN_GRAPH_FILENAME).read_text())
    assert stable["version"] == dbt_run_graph.RUN_GRAPH_VERSION
    assert stable["meta"]["invocation_id"] == "inv-1"

    html = out.read_text()
    assert out.name == dbt_run_graph.EXECUTION_GRAPH_FILENAME
    assert "<title>fraud run</title>" in html
    assert "cytoscape" in html and "dagre" in html
    assert 'src="http' not in html and "https://" not in html.split("Copyright")[0][:2000]
    assert "</script>" not in json.dumps(stable).replace("</", "<\\/")


def test_compiled_sql_falls_back_to_compiled_file(tmp_path):
    manifest = make_manifest()
    compiled = tmp_path / "compiled" / "debitcard_fraud" / "models" / "m.sql"
    compiled.parent.mkdir(parents=True)
    compiled.write_text("select 2")
    del manifest["nodes"][MODEL_ID]["compiled_code"]
    manifest["nodes"][MODEL_ID]["compiled_path"] = str(compiled)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "run_results.json").write_text(json.dumps(make_run_results()))

    graph = dbt_run_graph.build_run_graph(tmp_path)

    by_id = {node["id"]: node for node in graph["nodes"]}
    assert by_id[MODEL_ID]["detail"]["compiled_sql"] == "select 2"


def test_missing_run_results_falls_back_to_full_project_dag(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps(make_manifest()))

    graph = dbt_run_graph.build_run_graph(tmp_path)

    assert {node["id"] for node in graph["nodes"]} == {
        MODEL_ID,
        TEST_ID,
        SOURCE_ID,
        UNSELECTED_ID,
    }
    assert all(node["status"] == "not_run" for node in graph["nodes"])
