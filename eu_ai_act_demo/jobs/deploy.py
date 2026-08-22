"""Job 3: deploy the latest model version, and tag the deployment.

The deployment is the artifact an auditor asks about first, because it is the
one making decisions about people. It is tagged as soon as it exists, before it
is started.
"""

from __future__ import annotations

import hopsworks
from eu_ai_act import SCHEMA_NAME, value


MODEL_NAME = "credit_scoring_eu"
DEPLOYMENT_NAME = "creditscoringeu"


def main() -> None:
    project = hopsworks.login()
    registry = project.get_model_registry()

    model = registry.get_best_model(MODEL_NAME, "auc", "max")
    print(f"deploying {model.name} version {model.version}")

    # A plain Python model refuses to deploy without a predictor script.
    deployment = model.deploy(
        name=DEPLOYMENT_NAME,
        script_file=f"/Projects/{project.name}/Resources/predictor.py",
    )
    deployment.add_tag(
        SCHEMA_NAME,
        value(
            "serving deployment, which is what makes decisions about applicants",
            data_governance=(
                "Serves model version "
                f"{model.version} against the online feature store. Inference "
                "requests and scores are logged for 365 days so an individual "
                "decision can be reconstructed."
            ),
        ),
    )
    print(f"tagged deployment {deployment.name}")

    deployment.start(await_running=False)
    print("deployment starting; the tag is already on it")


if __name__ == "__main__":
    main()
