"""
Deploy the online-serving fraud demo (serving_app.py) as a Hopsworks Streamlit app.

This app calls the deployed KServe model endpoint (`fraudifserving`) and reports
prediction latency. It reuses the `debit` environment created for app.py — which
already has streamlit + polars + scikit-learn + matplotlib + joblib — so no new
requirements install is needed (hopsworks/hsml come from the base image).

Usage:
    python3 deploy_serving_app.py
    python3 deploy_serving_app.py --stop
    python3 deploy_serving_app.py --delete
"""

import argparse

import hopsworks


APP_NAME = "fraud_serving_demo"
# Hopsworks (project) path to the app file — the repo tree lives here on HopsFS.
APP_PATH = "Users/jim00000/debitcard/src/inference/serving_app.py"
ENV_NAME = "debit"


def main():
    parser = argparse.ArgumentParser(description="Deploy the online-serving fraud demo Streamlit app")
    parser.add_argument("--stop", action="store_true", help="Stop the app if running")
    parser.add_argument("--delete", action="store_true", help="Delete the app")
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

    # Reuse the 'debit' environment (created for app.py). It already has every
    # library serving_app.py needs, so there is nothing extra to install.
    env_api = project.get_environment_api()
    env = env_api.get_environment(ENV_NAME)
    if env is None:
        raise RuntimeError(
            f"Environment '{ENV_NAME}' not found — run deploy_app.py first to create it."
        )
    print(f"Reusing environment '{ENV_NAME}'.")

    print(f"Creating app '{APP_NAME}'...")
    app = apps.create_app(
        name=APP_NAME,
        app_path=APP_PATH,
        environment=ENV_NAME,
        memory=2048,
        cores=1.0,
    )

    print("Starting app (waiting for Streamlit to be ready)...")
    app.run(await_serving=True)

    if app.serving:
        print("\nApp is live!")
        print(f"  URL: {app.app_url}")
        print(f"  Hopsworks UI: {app.get_url()}")
    else:
        print(f"\nApp state: {app.state}")
        print("Check Hopsworks UI for logs.")


if __name__ == "__main__":
    main()
