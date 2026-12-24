import os

from dotenv import find_dotenv, load_dotenv
from github import Auth, Github

load_dotenv(find_dotenv("config.env"))

token = os.environ.get("GITHUB")
repo_name = os.environ.get("GITHUB_REPOSITORY")
auth = Auth.Token(token)
git = Github(auth=auth)
repo = git.get_repo(repo_name)
workflows = repo.get_workflows()
refused = []
for workflow in workflows:
    # After 60 quiet days GitHub pauses every schedule, this job's own too, so the
    # active ones are enabled again each day. One that a person disabled stays off.
    if workflow.state not in {"active", "disabled_inactivity"}:
        print(f"{workflow.name} stays {workflow.state}")
    # PyGithub answers a refusal with False and raises nothing.
    elif not workflow.enable():
        refused.append(workflow.name)
git.close()
if refused:
    raise SystemExit(f"GitHub refused to enable {', '.join(refused)}")
