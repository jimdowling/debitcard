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
# Path within HopsFS — the project directory where the files already live
APP_PATH = "Users/meb10000/debitcard/app.py"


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

    # Create and run app — reference app.py in its current location
    print(f"Creating app '{APP_NAME}'...")
    app = apps.create_app(
        name=APP_NAME,
        app_path=APP_PATH,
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
