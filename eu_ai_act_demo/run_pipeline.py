"""Register the EU AI Act tag schema, then run the pipeline that uses it.

    python run_pipeline.py --host <cluster> --api-key-file <path>

What it does, in order:

  1. Registers the `eu_ai_act` tag schema. Cluster-wide, so it needs the
     platform-administrator role; pass --skip-schema if an admin has already
     done it and your key is a project key.
  2. Uploads the three job scripts, and tags the dataset they live in.
  3. Creates and runs one Hopsworks job per pipeline stage, tagging each job.
  4. Prints every attachment with the time it was recorded.

Each stage tags the artifacts it creates from inside the job, so nothing exists
untagged even briefly. This script tags the jobs themselves, which is the one
thing a job cannot do for itself before it exists.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import hopsworks
from eu_ai_act import SCHEMA_NAME, register, value


HERE = os.path.dirname(os.path.abspath(__file__))
JOBS_DIR = os.path.join(HERE, "jobs")

# Stage name -> (script, what the job's own tag says it governs).
STAGES = [
    (
        "eu_ai_act_feature_pipeline",
        "feature_pipeline.py",
        "job that builds the feature groups",
        "Reads the application and servicing systems and writes the feature "
        "groups; the run history is the record of when features were produced.",
    ),
    (
        "eu_ai_act_training_pipeline",
        "training_pipeline.py",
        "job that builds the training data and the model",
        "Materialises a frozen split and trains the model from it, so a model "
        "version can be traced to the job run that produced it.",
    ),
    (
        "eu_ai_act_deploy",
        "deploy.py",
        "job that deploys the model",
        "Promotes a registered model version to serving; the run history is the "
        "record of which version was live when.",
    ),
]

UPLOAD_DIR = "Resources"


def upload_sources(project) -> dict[str, str]:
    """Upload the job scripts and the shared schema module, and tag the dataset.

    The scripts import eu_ai_act, so that module travels with them; a PYTHON job
    runs with its application file's directory importable.
    """
    dataset_api = project.get_dataset_api()
    remote = {}
    # predictor.py is not a stage script, but deploy.py passes it to
    # model.deploy() as script_file, so it has to be staged too.
    for local in ["eu_ai_act.py", "predictor.py"] + [s[1] for s in STAGES]:
        path = os.path.join(HERE, local) if local == "eu_ai_act.py" else os.path.join(JOBS_DIR, local)
        uploaded = dataset_api.upload(path, UPLOAD_DIR, overwrite=True)
        remote[local] = f"/Projects/{project.name}/{uploaded}"
        print(f"uploaded {local}")

    # The dataset holding the code is part of the system's documentation trail.
    dataset_api.add(
        UPLOAD_DIR,
        SCHEMA_NAME,
        value(
            "dataset holding the pipeline source",
            data_governance=(
                "Holds the code that produces the features, the model and the "
                "deployment. Versioned in git; this copy is what the jobs ran."
            ),
        ),
    )
    print(f"tagged the {UPLOAD_DIR} dataset")
    return remote


def run_stage(project, name: str, app_path: str, artifact: str, governance: str,
              extra_files: str | None = None) -> None:
    """Create the job, tag it, run it, and fail loudly if it fails."""
    jobs_api = project.get_jobs_api()
    config = jobs_api.get_configuration("PYTHON")
    config["appPath"] = app_path
    if extra_files:
        # The stage scripts import eu_ai_act, so it has to be localized next to
        # them: a job's application file does not make its directory importable.
        config["files"] = extra_files
    config["description"] = f"EU AI Act demo: {artifact}."
    job = jobs_api.create_job(name, config)

    # Tagged before the first run: the job is an artifact of the system too, and
    # an audit that finds an untagged job cannot tell whether it was in scope.
    job.add_tag(SCHEMA_NAME, value(artifact, data_governance=governance))
    print(f"created and tagged job {name}")

    execution = job.run(await_termination=True)
    if execution.success is False:
        out, err = execution.download_logs()
        sys.exit(f"job {name} failed; logs at {out} and {err}")
    print(f"job {name} finished")


def report(project) -> None:
    """Print every attachment of the schema, with the time it was recorded."""
    from hopsworks.core.tag_schemas_api import TagSchemasApi

    usage = TagSchemasApi().usage(SCHEMA_NAME)
    print(f"\n{SCHEMA_NAME}: {usage['attachmentCount']} attachment(s)")
    for reference in usage.get("references") or []:
        print(f"  {reference.get('kind'):<16} {reference.get('name')}")

    fs = project.get_feature_store()
    for fg_name in ("credit_applications", "credit_repayments"):
        fg = fs.get_feature_group(fg_name, version=1)
        attached = fg.get_tags_metadata().get(SCHEMA_NAME)
        if attached is not None:
            print(f"  {fg_name} tagged at {attached.created_on}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", help="Hopsworks host; omit inside the cluster.")
    parser.add_argument("--project", help="Project to run in.")
    parser.add_argument("--api-key-file", help="File holding an API key.")
    parser.add_argument(
        "--skip-schema",
        action="store_true",
        help="The schema is already registered; skip the admin-only step.",
    )
    args = parser.parse_args()

    login = {}
    if args.host:
        login["host"] = args.host
    if args.project:
        login["project"] = args.project
    if args.api_key_file:
        login["api_key_file"] = args.api_key_file
    project = hopsworks.login(**login)
    print(f"project {project.name}")

    if not args.skip_schema:
        register()

    remote = upload_sources(project)
    started = time.time()
    for name, script, artifact, governance in STAGES:
        run_stage(project, name, remote[script], artifact, governance,
                  extra_files=remote["eu_ai_act.py"])
    print(f"\npipeline finished in {time.time() - started:.0f}s")

    report(project)


if __name__ == "__main__":
    main()
