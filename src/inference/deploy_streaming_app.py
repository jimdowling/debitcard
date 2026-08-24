"""Deploy the streaming fraud dashboard as a separate Hopsworks app."""

import argparse
from pathlib import Path

import hopsworks


APP_NAME = "fraud_streaming_dashboard"
APP_ENV_NAME = "debit-streaming"
APP_BASE_ENV_NAME = "python-app-pipeline"
TRAIN_ENV_NAME = "debit-streaming-train"
TRAIN_BASE_ENV_NAME = "python-feature-pipeline"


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


def prepare_environment(environment_api, name, base_name, description, requirements):
    environment = environment_api.get_environment(name)
    if environment is not None:
        # Re-applying requirements to an environment that already has them
        # fails server-side with 'rawLibraries is null', which would make every
        # run after the first one abort before the app is deployed.
        print(f"Environment '{name}' already exists; keeping its libraries.")
        return environment
    environment = environment_api.create_environment(
        name,
        description=description,
        base_environment_name=base_name,
    )
    print(f"Created environment '{name}'.")
    environment.install_requirements(requirements, await_installation=True)
    print(f"Applied requirements to '{name}'.")
    return environment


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
    prepare_environment(
        environment_api,
        TRAIN_ENV_NAME,
        TRAIN_BASE_ENV_NAME,
        "Training runtime for the debit-card streaming fraud model",
        requirements_path,
    )
    prepare_environment(
        environment_api,
        APP_ENV_NAME,
        APP_BASE_ENV_NAME,
        "Runtime for the debit-card streaming fraud dashboard",
        requirements_path,
    )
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
        environment=APP_ENV_NAME,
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
