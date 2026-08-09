"""
Deploy the Fraud Scoring Dashboard as a Hopsworks Streamlit app.

Uses app.py, scoring.py, and synth_utils.py from the project directory directly.

Usage:
    python3 deploy_app.py
    python3 deploy_app.py --stop
    python3 deploy_app.py --delete
"""

import argparse
from pathlib import Path

import hopsworks


APP_NAME = "fraud_scoring_dashboard"
ENV_NAME = "debit"
BASE_ENV_NAME = "python-app-pipeline"


def repo_dataset_path(override=None):
    if override:
        return override.strip("/")

    repo_dir = Path(__file__).resolve().parents[2]
    try:
        return repo_dir.relative_to("/hopsfs").as_posix()
    except ValueError as error:
        raise RuntimeError(
            "Cannot infer the HopsFS repository path outside a Hopsworks mount. "
            "Pass --repo-dir Users/<user>/debitcard."
        ) from error


def main():
    parser = argparse.ArgumentParser(description="Deploy fraud scoring Streamlit app to Hopsworks")
    parser.add_argument("--stop", action="store_true", help="Stop the app if running")
    parser.add_argument("--delete", action="store_true", help="Delete the app")
    parser.add_argument(
        "--repo-dir",
        help="Project-relative HopsFS repository path. Inferred from /hopsfs when omitted.",
    )
    args = parser.parse_args()

    print("Connecting to Hopsworks...")
    project = hopsworks.login()
    apps = project.get_app_api()

    if args.stop:
        app = apps.get_app(APP_NAME)
        if app:
            print(f"Stopping '{APP_NAME}'...")
            app.stop()
            print("Stopped.")
        else:
            print(f"App '{APP_NAME}' not found.")
        return

    if args.delete:
        app = apps.get_app(APP_NAME)
        if app:
            print(f"Deleting '{APP_NAME}'...")
            app.delete()
            print("Deleted.")
        else:
            print(f"App '{APP_NAME}' not found.")
        return

    repo_dir = repo_dataset_path(args.repo_dir)
    app_path = f"{repo_dir}/src/inference/app.py"
    requirements_path = f"{repo_dir}/app-requirements.txt"

    # Set up the 'debit' environment (clone from python-app-pipeline if needed)
    env_api = project.get_environment_api()
    env = env_api.get_environment(ENV_NAME)
    if env is None:
        print(f"Cloning '{BASE_ENV_NAME}' as '{ENV_NAME}'...")
        env = env_api.create_environment(
            ENV_NAME,
            description="Cloned from python-app-pipeline for fraud scoring dashboard",
            base_environment_name=BASE_ENV_NAME,
        )
        print(f"  Environment '{ENV_NAME}' created.")
    else:
        print(f"Environment '{ENV_NAME}' already exists.")

    print("Applying pinned requirements (this takes a couple of minutes)...")
    env.install_requirements(requirements_path, await_installation=True)
    print("  Requirements installed.")

    existing = apps.get_app(APP_NAME)
    if existing is not None:
        print(f"Replacing existing app '{APP_NAME}'...")
        try:
            existing.stop()
        except Exception as error:
            print(f"  Stop returned {type(error).__name__}; continuing with replacement.")
        existing.delete()

    # Create and run app — reference app.py in its current location
    print(f"Creating app '{APP_NAME}'...")
    app = apps.create_app(
        name=APP_NAME,
        app_path=app_path,
        environment=ENV_NAME,
        memory=2048,
        cores=1.0,
    )

    print("Starting app (waiting for Streamlit to be ready)...")
    app.run(await_serving=True)

    if app.serving:
        print(f"\nApp is live!")
        print(f"  URL: {app.app_url}")
        print(f"  Hopsworks UI: {app.get_url()}")
    else:
        print(f"\nApp state: {app.state}")
        print("Check Hopsworks UI for logs.")


if __name__ == "__main__":
    main()
