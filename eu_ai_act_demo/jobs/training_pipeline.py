"""Job 2: feature view, training data, model. Tag each of the three.

The training data is tagged through the feature view that produced it, which is
where the training-dataset tag API lives, and the model is tagged before it is
deployed so the deployment never refers to an untagged model.
"""

from __future__ import annotations

import os
import tempfile

import hopsworks
import joblib
from eu_ai_act import SCHEMA_NAME, value
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split


MODEL_NAME = "credit_scoring_eu"


def main() -> None:
    project = hopsworks.login()
    fs = project.get_feature_store()

    applications = fs.get_feature_group("credit_applications", version=1)
    repayments = fs.get_feature_group("credit_repayments", version=1)

    query = applications.select(
        ["income_eur", "employment_months", "existing_loans"]
    ).join(repayments.select(["missed_payments_24m", "defaulted"]), on=["application_id"])

    feature_view = fs.get_or_create_feature_view(
        name="credit_scoring",
        version=1,
        description="Features and label for the credit-scoring model.",
        query=query,
        labels=["defaulted"],
    )
    feature_view.add_tag(
        SCHEMA_NAME,
        value(
            "feature view the model is trained and served from",
            data_governance=(
                "Joins application attributes to observed repayment outcomes on "
                "application_id. The join is point-in-time correct, so no outcome "
                "known only after the decision can leak into training."
            ),
        ),
    )
    print("tagged the feature view")

    # create_training_data, not create_train_test_split: the materialisation runs
    # as a Spark job inside the cluster, using the cluster's installed client, and
    # a newer caller passes arguments an older cluster environment rejects
    # (save_mode, in the case that sent this demo down a rabbit hole). One
    # materialised set, split below with scikit-learn, keeps the whole thing on
    # the call the cluster is known to accept.
    td_version, _ = feature_view.create_training_data(
        statistics_config=False, write_options={"wait_for_job": True}
    )
    feature_view.add_training_dataset_tag(
        td_version,
        SCHEMA_NAME,
        value(
            f"training data, version {td_version}",
            data_governance=(
                "A frozen materialisation of the feature view, retained so a "
                "decision can be reproduced against the exact data the model saw. "
                "The train/test split is taken from it in the training job."
            ),
        ),
    )
    print(f"tagged training data version {td_version}")

    features, labels = feature_view.get_training_data(td_version)
    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, random_state=7
    )
    classifier = LogisticRegression(max_iter=1000)
    classifier.fit(x_train, y_train.values.ravel())
    auc = roc_auc_score(y_test, classifier.predict_proba(x_test)[:, 1])
    print(f"test AUC {auc:.3f}")

    model_dir = tempfile.mkdtemp()
    joblib.dump(classifier, os.path.join(model_dir, "model.pkl"))

    registry = project.get_model_registry()
    model = registry.python.create_model(
        name=MODEL_NAME,
        metrics={"auc": auc},
        description="Logistic regression over the credit_scoring feature view.",
        feature_view=feature_view,
        training_dataset_version=td_version,
    )
    model.save(model_dir)
    model.add_tag(
        SCHEMA_NAME,
        value(
            f"model version {model.version}",
            data_governance=(
                f"Trained on training data version {td_version} of the credit_scoring "
                "feature view; the lineage from model to that exact split is recorded "
                "in the registry."
            ),
        ),
    )
    print(f"tagged model version {model.version}")


if __name__ == "__main__":
    main()
