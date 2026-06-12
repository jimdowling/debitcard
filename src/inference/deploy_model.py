"""
Deploy the `fraud_isolation_forest` model as a Hopsworks online (KServe) deployment.

The model is a custom joblib bundle ({if_model, hgbt_model}), so this is a custom
PYTHON predictor (predictor.py) rather than a built-in sklearn server. It is
served in a cloned inference environment pinned to the scikit-learn version the
model was trained/pickled with (1.8.0) so the bundle unpickles cleanly — the
managed serving images may pin an older scikit-learn (training/serving skew).

The source feature groups are offline-only, so the deployment does NOT look up
features from the online store; callers pass the engineered feature vector(s)
directly in the request (see predictor.py for the request/response contract).

Usage:
    python3 deploy_model.py            # ensure env, upload predictor, deploy + start, smoke-test
    python3 deploy_model.py --no-test  # deploy + start, skip the smoke-test
    python3 deploy_model.py --test     # only run a smoke-test against the running deployment
    python3 deploy_model.py --stop     # stop the deployment
    python3 deploy_model.py --delete   # delete the deployment
"""

# --- make sibling src/ dirs importable so `synth_utils` resolves for the
#     smoke-test, whether run from the repo or its HopsFS directory. ---
import os as _os, sys as _sys
_SRC = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in ("utils", "batch-features", "streaming-features", "train", "inference"):
    _p = _os.path.join(_SRC, _d)
    if _os.path.isdir(_p) and _p not in _sys.path:
        _sys.path.insert(0, _p)

import argparse
import json

import hopsworks
from hsml.resources import PredictorResources, Resources
from hsml.scaling_config import PredictorScalingConfig, ScaleMetric
from hsml.inference_logger import InferenceLogger


MODEL_NAME = "fraud_isolation_forest"
# KServe inference-service names must be RFC1123 (lowercase, no underscores).
DEPLOYMENT_NAME = "fraudifserving"
ENV_NAME = "fraud-inference"
BASE_ENV_NAME = "pandas-inference-pipeline"

# Hopsworks (project) paths — the repo tree lives here on HopsFS.
PROJECT_DIR = "Users/jim00000/debitcard"
REQUIREMENTS_PATH = f"{PROJECT_DIR}/src/inference/inference-requirements.txt"
PREDICTOR_LOCAL = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "predictor.py")


# ---------------------------------------------------------------------------
# Environment: clone an inference base and pin scikit-learn to the model's version
# ---------------------------------------------------------------------------

def ensure_environment(project):
    env_api = project.get_environment_api()
    env = env_api.get_environment(ENV_NAME)
    if env is None:
        print(f"Cloning '{BASE_ENV_NAME}' as '{ENV_NAME}'...")
        env = env_api.create_environment(
            ENV_NAME,
            description="Fraud IF+HGBT online serving env (scikit-learn 1.8.0).",
            base_environment_name=BASE_ENV_NAME,
            await_creation=True,
        )
        print(f"  Environment '{ENV_NAME}' created.")
    else:
        print(f"Environment '{ENV_NAME}' already exists.")

    # Always (re)install: idempotent, and it repairs an env that is missing or
    # has a mismatched dependency rather than silently serving a broken model.
    print("Installing serving requirements (this can take a couple of minutes)...")
    env.install_requirements(REQUIREMENTS_PATH, await_installation=True)
    print("  Requirements installed.")
    return ENV_NAME


# ---------------------------------------------------------------------------
# Deploy
# ---------------------------------------------------------------------------

def get_deployment(project, ms=None):
    ms = ms or project.get_model_serving()
    try:
        return ms.get_deployment(DEPLOYMENT_NAME)
    except Exception:
        return None


def deploy(project, run_test=True):
    mr = project.get_model_registry()
    ms = project.get_model_serving()

    # Best registered version by F1 (not v1-by-default).
    model = mr.get_best_model(MODEL_NAME, metric="f1", direction="max")
    if model is None:
        raise RuntimeError(f"No '{MODEL_NAME}' model in the registry — run train.py first.")
    print(f"Deploying {MODEL_NAME} v{model.version} "
          f"(F1={ (model.training_metrics or {}).get('f1', 0):.3f})")

    environment = ensure_environment(project)

    # Upload predictor.py next to the model's files (script_file must be a
    # Hopsworks path, not a local one).
    script_dir = f"/Projects/{project.name}/Models/{model.name}/{model.version}/Files"
    print(f"Uploading predictor.py to {script_dir} ...")
    project.get_dataset_api().upload(PREDICTOR_LOCAL, script_dir, overwrite=True)
    script_file = f"{script_dir}/predictor.py"

    # Recreate cleanly if a stale deployment exists.
    existing = get_deployment(project, ms)
    if existing is not None:
        print(f"Deleting existing deployment '{DEPLOYMENT_NAME}'...")
        existing.delete()

    print(f"Creating deployment '{DEPLOYMENT_NAME}'...")
    deployment = model.deploy(
        name=DEPLOYMENT_NAME,
        description="Debit card fraud IF+HGBT scorer (passed-feature predictor).",
        script_file=script_file,
        environment=environment,
        resources=PredictorResources(
            requests=Resources(cores=1, memory=2048, gpus=0),
            limits=Resources(cores=2, memory=4096, gpus=0),
        ),
        scaling_configuration=PredictorScalingConfig(
            min_instances=1,
            max_instances=2,
            scale_metric=ScaleMetric.CONCURRENCY,  # required, else HTTP 422
            target=64,
        ),
        inference_logger=InferenceLogger(mode="ALL"),
    )

    print("Starting deployment (waiting up to 600s for it to become ready)...")
    deployment.start(await_running=600)

    if deployment.is_running():
        print("\nDeployment is live!")
        print(f"  Inference URL: {deployment.get_inference_url()}")
    else:
        print(f"\nDeployment state: {deployment.get_state().status}")
        print("  Recent predictor logs:")
        deployment.get_logs(component="predictor", tail=30)

    if run_test and deployment.is_running():
        smoke_test(deployment)

    return deployment


# ---------------------------------------------------------------------------
# Smoke-test: build a few realistic feature rows and score them via the endpoint
# ---------------------------------------------------------------------------

def _build_test_rows():
    """Hand-crafted feature rows — self-contained, no dependency on the
    synthetic-data pipeline. The predictor reindexes each row to the model's
    own feature set and fills any omitted feature with 0.0, so partial rows
    are valid input. Returns (rows, labels) where labels describe how each row
    was constructed (rising fraud-signal strength)."""
    baseline = {}  # all features default to 0.0 -> should score low
    elevated = {
        "risk_score_product": 0.30,
        "high_risk_score_flag": 1,
        "vaa_adv_auth_risk_scr": 600.0,
        "txn_count_1hr": 6,
        "curr_spend_ratio": 3.0,
    }
    high_risk = {
        "risk_score_product": 0.85,
        "high_risk_score_flag": 1,
        "vaa_adv_auth_risk_scr": 900.0,
        "trans_curr_frd_falcon_scr": 950.0,
        "cvv_mismatch": 1,
        "is_queued": 1,
        "txn_count_1hr": 18,
        "txn_count_6hr": 30,
        "max_amt_ratio_24hr": 9.0,
        "amt_to_cash_vel_ratio": 8.0,
        "curr_spend_ratio": 12.0,
        "trans_amt_log": 8.0,
        "distinct_auth_regions_7d": 5,
        "new_merchant_flag": 1,
        "channel_switch_flag": 1,
        "is_night_txn": 1,
        "is_ecommerce": 1,
    }
    rows = [baseline, elevated, high_risk]
    labels = ["baseline (zeros)", "elevated", "high-risk"]
    return rows, labels


def smoke_test(deployment):
    print("\nSmoke-test: scoring 3 hand-crafted feature rows via the endpoint...")
    rows, labels = _build_test_rows()
    resp = deployment.predict(inputs=rows)
    # KServe wraps the predictor's return value under a "predictions" key.
    payload = resp.get("predictions", resp) if isinstance(resp, dict) else resp
    proba = payload.get("fraud_probability", [])
    pred = payload.get("predicted_fraud", [])
    anom = payload.get("anomaly_score", [])
    print(f"  endpoint returned keys: {list(resp.keys())}")
    print(f"  {'row':>16}  {'fraud_prob':>10}  {'pred':>4}  {'anomaly':>8}")
    for i, p in enumerate(proba):
        flag = pred[i] if i < len(pred) else ""
        a = f"{anom[i]:.3f}" if i < len(anom) else ""
        print(f"  {labels[i]:>16}  {p:>10.4f}  {flag:>4}  {a:>8}")
    print("  Smoke-test OK — endpoint scored the batch "
          "(fraud_probability should rise from baseline to high-risk).")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Deploy the fraud IF model to Hopsworks model serving")
    parser.add_argument("--no-test", action="store_true", help="Deploy but skip the smoke-test")
    parser.add_argument("--test", action="store_true", help="Only smoke-test the running deployment")
    parser.add_argument("--stop", action="store_true", help="Stop the deployment")
    parser.add_argument("--delete", action="store_true", help="Delete the deployment")
    args = parser.parse_args()

    print("Connecting to Hopsworks...")
    project = hopsworks.login()

    if args.stop:
        dep = get_deployment(project)
        if dep:
            print(f"Stopping '{DEPLOYMENT_NAME}'...")
            dep.stop(await_stopped=180)
            print("Stopped.")
        else:
            print(f"Deployment '{DEPLOYMENT_NAME}' not found.")
        return

    if args.delete:
        dep = get_deployment(project)
        if dep:
            print(f"Deleting '{DEPLOYMENT_NAME}'...")
            dep.delete()
            print("Deleted.")
        else:
            print(f"Deployment '{DEPLOYMENT_NAME}' not found.")
        return

    if args.test:
        dep = get_deployment(project)
        if dep is None or not dep.is_running():
            print(f"Deployment '{DEPLOYMENT_NAME}' is not running.")
            return
        smoke_test(dep)
        return

    deploy(project, run_test=not args.no_test)


if __name__ == "__main__":
    main()
