"""Deploy the streaming fraud dashboard as a separate Hopsworks app."""

import argparse
from pathlib import Path

import hopsworks


APP_NAME = "fraud_streaming_dashboard"
ENV_NAME = "debit-streaming"
BASE_ENV_NAME = "python-app-pipeline"


def repo_dataset_path(override=None):
    if override:
        return override.strip("/")

    repository = Path(__file__).resolve().parents[2]
    try:
        return repository.relative_to("/hopsfs").as_posix()
    except ValueError as error:
        raise RuntimeError(
            "Cannot infer the HopsFS repository path outside a Hopsworks mount. "
            "Pass --repo-dir Users/<user>/debitcard."
        ) from error


def main():
    parser = argparse.ArgumentParser(description="Deploy the streaming fraud dashboard")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--stop", action="store_true", help="Stop the streaming app")
    action.add_argument("--delete", action="store_true", help="Delete the streaming app")
    action.add_argument(
        "--prepare-only",
        action="store_true",
        help="Prepare the environment without creating the app",
    )
    parser.add_argument(
        "--repo-dir",
        help="Project-relative HopsFS repository path. Inferred from /hopsfs when omitted.",
    )
    args = parser.parse_args()

    project = hopsworks.login()
    apps = project.get_app_api()

    if args.stop or args.delete:
        app = apps.get_app(APP_NAME)
        if app is None:
            print(f"App '{APP_NAME}' not found.")
            return
        if args.stop:
            app.stop()
            print(f"Stopped '{APP_NAME}'.")
        else:
            app.delete()
            print(f"Deleted '{APP_NAME}'.")
        return

    repository = repo_dataset_path(args.repo_dir)
    app_path = f"{repository}/src/inference/streaming-app.py"
    requirements_path = f"{repository}/streaming-app-requirements.txt"

    environment_api = project.get_environment_api()
    environment = environment_api.get_environment(ENV_NAME)
    if environment is None:
        environment = environment_api.create_environment(
            ENV_NAME,
            description="Runtime for the debit-card streaming fraud dashboard",
            base_environment_name=BASE_ENV_NAME,
        )
        print(f"Created environment '{ENV_NAME}'.")

    environment.install_requirements(requirements_path, await_installation=True)
    print(f"Applied requirements to '{ENV_NAME}'.")
    if args.prepare_only:
        return

    existing = apps.get_app(APP_NAME)
    if existing is not None:
        try:
            existing.stop()
        except Exception as error:
            print(f"Stop returned {type(error).__name__}; replacing the app.")
        existing.delete()

    app = apps.create_app(
        name=APP_NAME,
        app_path=app_path,
        environment=ENV_NAME,
        memory=2048,
        cores=1.0,
    )
    app.run(await_serving=True)
    if not app.serving:
        raise RuntimeError(f"App failed to become ready; current state is {app.state}")

    print(f"App URL: {app.app_url}")
    print(f"Hopsworks UI: {app.get_url()}")


if __name__ == "__main__":
    main()
