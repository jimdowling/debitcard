"""
OKR dashboards — tagging step (run FIRST).

Registers the global tag schemas the OKR dashboards depend on and attaches a
lifecycle + ownership tag to every feature group in the current project:

  * lifecycle_status  -> one of  rnd / uat / qa / production
  * team_owner        -> owning team

The OKR dashboards read these tags (through MySQL, in build_okr_meta_fgs.py) to
drive the pipeline-lifecycle funnel, the OKR production counts, the stagnation
grid, etc.  "You need to tag your features to see the pipeline from R&D to
production."

Run order:
    1. tag_feature_groups.py      <-- this file
    2. build_okr_meta_fgs.py
    3. build_okr_dashboards.py

IMPORTANT: Registering tag *schemas* requires the **HOPS_ADMIN** platform role.
A project Data Owner is not sufficient.  If you are not an admin, ask a platform
administrator to run this once; afterwards any project member can re-run it
(re-tagging needs no admin rights once the schemas exist).

The script is project-agnostic: it tags whatever feature groups exist in the
project returned by `hopsworks.login()`.
"""
import hopsworks

# Lifecycle stages, in pipeline order R&D -> production.
LIFECYCLE_STAGES = ["rnd", "uat", "qa", "production"]
TEAMS = ["fraud", "payments", "risk", "data_platform"]


def stage_for(idx, n):
    """Deterministically spread feature groups across lifecycle stages.

    Oldest groups (lower idx after sorting by creation) are more mature, so
    they land closer to `production`; newest ones are still in `rnd`.
    """
    if n <= 1:
        return "production"
    pos = idx / (n - 1)                       # 0.0 (oldest) .. 1.0 (newest)
    stage_idx = int(round((1 - pos) * (len(LIFECYCLE_STAGES) - 1)))
    return LIFECYCLE_STAGES[stage_idx]


def register_tag_schemas():
    """Register the global tag schemas (idempotent). Requires HOPS_ADMIN."""
    from hopsworks_common.core.tag_schemas_api import TagSchemasApi

    api = TagSchemasApi()
    existing = {s["name"] for s in api.list().get("items", [])}
    for name in ("lifecycle_status", "team_owner"):
        if name in existing:
            print(f"  tag schema '{name}' already registered")
            continue
        try:
            api.create(name, {"type": "string"})
            print(f"  registered tag schema '{name}'")
        except PermissionError as e:
            raise SystemExit(
                f"Cannot register tag schema '{name}': {e}\n"
                "You must be a Hopsworks platform administrator (HOPS_ADMIN) "
                "to create tag schemas. Ask an admin to run this once, then "
                "re-run as a normal project member."
            )


def tag_feature_groups(fs):
    """Attach lifecycle_status + team_owner tags to each FG (idempotent)."""
    fgs = [fg for fg in fs.get_feature_groups() if not fg.name.startswith("okr_")]
    fgs_sorted = sorted(fgs, key=lambda f: (f.created or "", f.id))
    n = len(fgs_sorted)
    for i, fg in enumerate(fgs_sorted):
        status = stage_for(i, n)
        team = TEAMS[fg.id % len(TEAMS)]
        fg.add_tag("lifecycle_status", status)
        fg.add_tag("team_owner", team)
        print(f"  tagged {fg.name} v{fg.version}: status={status}, team={team}")


def main():
    project = hopsworks.login()
    fs = project.get_feature_store()
    print(f"Project: {project.name} (id={project.id})")

    print("\n[1/2] Registering tag schemas (needs HOPS_ADMIN)")
    register_tag_schemas()

    print("\n[2/2] Tagging feature groups")
    tag_feature_groups(fs)

    print("\nDONE — run build_okr_meta_fgs.py next.")


if __name__ == "__main__":
    main()
