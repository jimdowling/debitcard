"""
Deploy the registered fraud_isolation_forest model as a KServe deployment.

Serves through fraud_predictor.py (uploaded with this repo), so the deployment
runs the Hopsworks inference pipeline image and keeps disk logging available.

Usage:
    python3 deploy_model.py
    python3 deploy_model.py --stop
    python3 deploy_model.py --delete
"""

import argparse

import hopsworks


DEPLOYMENT_NAME = "frauddetector"
MODEL_NAME = "fraud_isolation_forest"


def project_relative_home(project):
    return project.home_path.split(f"/Projects/{project.name}/", 1)[1]


def main():
    parser = argparse.ArgumentParser(description="Deploy the fraud model on KServe")
    parser.add_argument("--stop", action="store_true", help="Stop the deployment")
    parser.add_argument("--delete", action="store_true", help="Delete the deployment")
    args = parser.parse_args()

    print("Connecting to Hopsworks...")
    project = hopsworks.login()
    ms = project.get_model_serving()

    if args.stop or args.delete:
        deployment = ms.get_deployment(DEPLOYMENT_NAME)
        if deployment is None:
            print(f"Deployment '{DEPLOYMENT_NAME}' not found.")
            return
        print(f"Stopping '{DEPLOYMENT_NAME}'...")
        deployment.stop()
        if args.delete:
            print(f"Deleting '{DEPLOYMENT_NAME}'...")
            deployment.delete()
        return

    mr = project.get_model_registry()
    model = mr.get_model(MODEL_NAME)
    print(f"Model: {model.name} v{model.version}")

    existing = ms.get_deployment(DEPLOYMENT_NAME)
    if existing is not None:
        print(f"Deployment '{DEPLOYMENT_NAME}' already exists; starting it.")
        deployment = existing
    else:
        home = project_relative_home(project)
        script_file = f"/Projects/{project.name}/{home}/debitcard/src/inference/fraud_predictor.py"
        deployment = model.deploy(
            name=DEPLOYMENT_NAME,
            script_file=script_file,
            resources={"num_instances": 1, "requests": {"cores": 0.5, "memory": 1024}},
        )
        print(f"Created deployment '{deployment.name}' (predictor script: {script_file})")

    print("Starting (this can take a few minutes on first start)...")
    deployment.start(await_running=600)
    print(f"Deployment '{deployment.name}' is running.")


if __name__ == "__main__":
    main()
