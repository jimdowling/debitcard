"""Clone the Hopsworks dbt environment and install its requirements."""

import argparse

import hopsworks

ENVIRONMENT_NAME = "debitcard-dbt"
BASE_ENVIRONMENT_NAME = "pandas-training-pipeline"


def requirements_path(project) -> str:
    home_relative = project.home_path.split(f"/Projects/{project.name}/", 1)[1]
    return f"{home_relative}/debitcard/dbt-requirements.txt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--update",
        action="store_true",
        help="Install requirements in an environment that already exists.",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Delete and recreate the environment before installing requirements.",
    )
    args = parser.parse_args()

    project = hopsworks.login()
    env_api = project.get_environment_api()
    environment = env_api.get_environment(ENVIRONMENT_NAME)
    if environment is not None and args.recreate:
        environment.delete()
        environment = None
    created = environment is None
    if created:
        environment = env_api.create_environment(
            ENVIRONMENT_NAME,
            description="dbt and Trino environment for debit-card batch fraud features",
            base_environment_name=BASE_ENVIRONMENT_NAME,
            await_creation=True,
        )
    if created or args.update:
        environment.install_requirements(
            requirements_path(project), await_installation=True
        )
    print(f"Environment {ENVIRONMENT_NAME} is ready")


if __name__ == "__main__":
    main()
