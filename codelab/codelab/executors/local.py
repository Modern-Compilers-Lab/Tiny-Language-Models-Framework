"""Run a command on this machine and wait for it."""
import subprocess


def run(command, cwd=None, env=None):
    """Run `command` (a list), streaming its output; return its exit code."""
    completed = subprocess.run(command, cwd=cwd, env=env)
    if completed.returncode != 0:
        print(f"[codelab] command failed with exit code {completed.returncode}")
    return completed.returncode
