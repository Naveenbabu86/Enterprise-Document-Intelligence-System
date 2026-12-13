
import os
from dotenv import load_dotenv

load_dotenv(override=True)

from langsmith import Client, traceable

client = Client()

print("Tracing enabled:", os.getenv("LANGSMITH_TRACING"))
print("Project:", os.getenv("LANGSMITH_PROJECT"))

@traceable(
    name="EDIS_Tracing_Test",
    project_name="EDIS",
    client=client
)
def test_tracing():
    return {
        "project": "EDIS",
        "status": "Tracing working"
    }

print("\nStarting trace...")

result = test_tracing()

print("Result:", result)

# Flush pending trace uploads
client.flush()

print("\nChecking EDIS project...")

runs = list(
    client.list_runs(
        project_name="EDIS",
        limit=10
    )
)

print("Runs found:", len(runs))

for run in runs:
    print("Name:", run.name)
    print("ID:", run.id)
