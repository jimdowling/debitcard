"""
Deploy the Fraud Scoring Dashboard as a Hopsworks Streamlit app.

Uses the app.py and synth_utils.py files from the project directory directly.

Usage:
    python3 deploy_app.py
    python3 deploy_app.py --stop
    python3 deploy_app.py --delete
"""

import argparse

import hopsworks


APP_NAME = "fraud_scoring_dashboard"
# Paths within HopsFS — the project directory where the files already live.
# app.py adds ../utils to sys.path at startup so it can import synth_utils from
# its sibling src/utils directory (the full src/ tree is present on HopsFS).
APP_PATH = "Users/jim00000/debitcard/src/inference/app.py"
REQUIREMENTS_PATH = "Users/jim00000/debitcard/app-requirements.txt"
ENV_NAME = "debit"
BASE_ENV_NAME = "python-app-pipeline"


def main():
    parser = argparse.ArgumentParser(description="Deploy fraud scoring Streamlit app to Hopsworks")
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

    # Set up the 'debit' environment (clone from python-app-pipeline if needed)
    env_api = project.get_environment_api()
    env = env_api.get_environment(ENV_NAME)
    if env is None:
        print(f"Cloning '{BASE_ENV_NAME}' as '{ENV_NAME}'...")
        env = env_api.create_environment(
            ENV_NAME,
            description="Cloned from python-app-pipeline for fraud scoring dashboard",
            base_environment_name=BASE_ENV_NAME,
            await_creation=True,
        )
        print(f"  Environment '{ENV_NAME}' created.")
    else:
        print(f"Environment '{ENV_NAME}' already exists.")

    # Always (re)install requirements so the environment stays in sync with
    # app-requirements.txt. Installs are idempotent — pip skips already-satisfied
    # packages — so this is cheap on a warm env, but it repairs an env that is
    # missing a dependency (e.g. joblib) that was added later or failed to
    # install on a prior deploy. Skipping this when the env exists silently
    # ships a broken app.
    print("Installing requirements (this can take a couple of minutes)...")
    env.install_requirements(REQUIREMENTS_PATH, await_installation=True)
    print("  Requirements installed.")

    # Create and run app — reference app.py in its current location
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
        print(f"\nApp is live!")
        print(f"  URL: {app.app_url}")
        print(f"  Hopsworks UI: {app.get_url()}")
    else:
        print(f"\nApp state: {app.state}")
        print("Check Hopsworks UI for logs.")


if __name__ == "__main__":
    main()
