import hopsworks

project = hopsworks.login()
dataset_api = project.get_dataset_api()
apps = project.get_app_api()

dataset_api.upload(
    "/hopsfs/Users/meb10000/debitcard/hello_app.py",
    "Resources",
    overwrite=True,
)

try:
    existing = apps.get_app("hello_app")
except Exception:
    existing = None
if existing:
    try:
        existing.stop()
    except Exception:
        pass
    existing.delete()

app = apps.create_app(
    name="hello_app",
    app_path="Resources/hello_app.py",
    environment="python-app-pipeline",
    memory=2048,
    cores=1.0,
)

app.run(await_serving=True)

print(f"State: {app.state}")
print(f"Serving: {app.serving}")
print(f"URL: {app.app_url}")
