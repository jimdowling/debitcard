"""
Deploy fraud_triage_agent.py as a Hopsworks agent deployment.

Usage:
    python3 deploy_agent.py
    python3 deploy_agent.py --stop
    python3 deploy_agent.py --delete
"""

import argparse
import os

import hopsworks


AGENT_NAME = "fraudtriage"
# The base agent environment ships the runtime the agent needs; reusing it
# skips the per-agent environment build deploy_agent would otherwise run.
ENVIRONMENT = "python-agent-pipeline"


def main():
    parser = argparse.ArgumentParser(description="Deploy the fraud triage agent")
    parser.add_argument("--stop", action="store_true", help="Stop the agent")
    parser.add_argument("--delete", action="store_true", help="Delete the agent")
    args = parser.parse_args()

    print("Connecting to Hopsworks...")
    project = hopsworks.login()
    ms = project.get_model_serving()

    if args.stop or args.delete:
        deployment = ms.get_deployment(AGENT_NAME)
        if deployment is None:
            print(f"Agent '{AGENT_NAME}' not found.")
            return
        print(f"Stopping '{AGENT_NAME}'...")
        deployment.stop()
        if args.delete:
            print(f"Deleting '{AGENT_NAME}'...")
            deployment.delete()
        return

    entry = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fraud_triage_agent.py")
    agent = ms.deploy_agent(
        entry=entry,
        name=AGENT_NAME,
        environment=ENVIRONMENT,
        description="Debit-card fraud triage agent (heartbeat + HTTP triage API)",
        resources={"num_instances": 1, "requests": {"cores": 0.25, "memory": 512}},
    )
    print(f"Agent '{agent.name}' deployed; starting...")
    agent.start(await_running=600)
    print(f"Agent '{agent.name}' is running.")


if __name__ == "__main__":
    main()
