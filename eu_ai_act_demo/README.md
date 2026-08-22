# EU AI Act tagging demo

Registers one schematized tag for the EU AI Act, then runs a credit-scoring
pipeline as Hopsworks jobs and attaches that tag to every artifact the pipeline
produces.

```
python run_pipeline.py --host <cluster> --api-key-file ~/.hopsworks/key
```

## What gets tagged

| Artifact | Tagged by | When |
|---|---|---|
| `Resources` dataset (holds the code) | `run_pipeline.py` | before the first job runs |
| 3 jobs | `run_pipeline.py` | at creation, before the first run |
| 2 feature groups | `jobs/feature_pipeline.py` | immediately after each insert |
| feature view | `jobs/training_pipeline.py` | at creation |
| training data | `jobs/training_pipeline.py` | after the split is materialised |
| model | `jobs/training_pipeline.py` | after `save`, before any deploy |
| deployment | `jobs/deploy.py` | at creation, before `start` |

Each stage tags what it creates, in the same script that created it, so no
artifact exists untagged. The orchestrator tags the jobs, which is the one thing
a job cannot do for itself before it exists.

## The schema

`eu_ai_act.py` defines it: a closed object (`additionalProperties: false`) with
every field required. A governance tag with optional fields records whatever each
team remembered, which is not evidence of anything.

Fields map to the regulation: `risk_class` (Article 6 and Annex III),
`role` (Article 3), `intended_purpose` (Article 13), `human_oversight`
(Article 14), `data_governance` (Article 10), `technical_documentation`
(Article 11 and Annex IV), `log_retention_days` (Article 12, floor of 180 days),
`conformity_assessment` (Article 43), plus an accountable owner and a review
date.

`data_governance` is the field that differs per artifact, because what the data
behind a feature group is is not what the data behind a deployment is. The rest
describes the system and is the same everywhere, which is what makes the tag
searchable as a set.

## Requirements

- **Registering the schema needs the platform-administrator role.** A tag schema
  is cluster-wide. Pass `--skip-schema` if an admin registered it already and you
  hold a project key.
- The jobs need `hopsworks`, `pandas`, `scikit-learn` and `joblib` in the job
  environment. The default Python environment carries them.
- `jobs/deploy.py` needs model serving (KServe) enabled on the cluster. Drop that
  stage from `STAGES` if it is not.

## Making the tag mandatory

Once the schema exists, an administrator can require it, so an artifact cannot be
created without it:

```python
# cluster-wide, for feature groups, feature views, training data, models,
# deployments and datasets
{"name": "eu_ai_act", "fgSpecific": True, "fvSpecific": True, "tdSpecific": True,
 "modelSpecific": True, "deploymentSpecific": True, "datasetSpecific": True}
```

POST that to `/api/admin/mandatorytags` (cluster) or
`/api/project/{id}/mandatorytags/project` (one project). Creation then fails with
`INVALID_MANDATORY_TAG` until the tag is supplied, which is the point: the
governance record stops being something to remember later.

## Reading it back

`run_pipeline.py` finishes by printing the schema's usage: every artifact that
carries it, and the attachment time for the feature groups. The same view is in
the UI under the schema in cluster settings, and in search:

```python
search = project.get_search_api()
search.feature_store(tag_filter={"name": "eu_ai_act", "key": "risk_class",
                                 "value": "high_risk"})
```
