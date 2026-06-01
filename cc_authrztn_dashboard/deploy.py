import hopsworks

project = hopsworks.login()
apps = project.get_app_api()

NAME = "cc_authrztn_dashboard"
APP_PATH = "Users/meb10000/cc_authrztn_dashboard/app.py"

try:
    existing = apps.get_app(NAME)
except Exception:
    existing = None
if existing:
    print(f"App '{NAME}' already exists (state={existing.state}); stopping & deleting it first.")
    try:
        existing.stop()
    except Exception as e:
        print("stop:", e)
    try:
        existing.delete()
    except Exception as e:
        print("delete:", e)

app = apps.create_app(
    name=NAME,
    app_path=APP_PATH,
    environment="python-app-pipeline",
    memory=4096,
    cores=1.0,
)
print("Created app, starting…")
app.run(await_serving=True)

app = apps.get_app(NAME)
print("state:", app.state, "serving:", app.serving)
try:
    print("URL:", app.get_url())
except Exception:
    print("URL:", getattr(app, "app_url", "n/a"))
