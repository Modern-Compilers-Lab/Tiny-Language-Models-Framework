"""python -m tinylm <command>

    lanes worker --queue Q --gpus 0,1 --name lane01    run queued jobs on these GPUs
    store ls [kind]                                    list stored datasets, models, ...
    runs <question> [--all]                            list run folders of a question
    audit [files] [--write]                            check printed paper numbers against runs
    new <topic/name>                                   create a question folder from the template
    list [what]                                        what is supported: questions, models, datasets, ...
"""
import argparse
import json
from pathlib import Path

TEMPLATE_README = """# {title}

Status: planned. Papers: none yet. Compute: .

## Question

What do we want to know, and why does it matter?

## Hypothesis

What do we expect, and why?

## How the experiment works

- Data: how it is generated or chosen, and how it is transformed.
- Models: trained or loaded; sizes; seeds.
- Measurements: what is measured, and how.
- Settings: the grid, and why these values.

## How the results answer the question

The comparison we make, and which result would confirm or refute the hypothesis.
(Written before running.)

## How to run it

    python experiment.py --all              # every cell here
    python experiment.py --all --on <exec>  # one cluster job per cell
    python experiment.py --summarize

## Results

(Short summary, with the run folders it comes from.)

## Notes

(Dated changes to the plan after it started, and observations.)
"""

TEMPLATE_EXPERIMENT = '''"""{title}: see README.md."""
from tinylm import cli, results

SEEDS = [1, 2, 3]


def run(seed):
    value = 0.0  # replace with the experiment
    results.add("results.csv", seed=seed, value=value)


def summarize():
    table = results.read("results.csv")
    print(table.describe())


if __name__ == "__main__":
    cli(run, grid=dict(seed=SEEDS), summarize=summarize, resources=dict(gpus=1, hours=1))
'''


def main():
    parser = argparse.ArgumentParser(prog="python -m tinylm")
    sub = parser.add_subparsers(dest="command", required=True)
    lanes = sub.add_parser("lanes")
    lanes.add_argument("action", choices=["worker"])
    lanes.add_argument("--queue", required=True)
    lanes.add_argument("--gpus", required=True)
    lanes.add_argument("--name", required=True)
    store_p = sub.add_parser("store")
    store_p.add_argument("action", choices=["ls"])
    store_p.add_argument("kind", nargs="?")
    runs_p = sub.add_parser("runs")
    runs_p.add_argument("question")
    runs_p.add_argument("--all", action="store_true", help="include failed and running runs")
    audit_p = sub.add_parser("audit")
    audit_p.add_argument("files", nargs="*")
    audit_p.add_argument("--write", action="store_true")
    audit_p.add_argument("--recheck", action="store_true")
    new = sub.add_parser("new")
    new.add_argument("question", help="topic/name")
    new.add_argument("--root", default="questions")
    from . import catalog
    sub.add_parser("list").add_argument("what", nargs="?", choices=catalog.CHOICES)
    args = parser.parse_args()

    if args.command == "lanes":
        from .executors import lanes as lanes_module
        lanes_module.worker(args.queue, [int(g) for g in args.gpus.split(",")], args.name)
    elif args.command == "store":
        from . import store
        for kind, name, item in store.list_items(args.kind):
            print(f"{kind}/{name}  {item.get('function')}  {item.get('finished')}")
    elif args.command == "runs":
        from . import runs
        for folder, config in runs.list_runs(args.question, status=None if args.all else "done"):
            print(f"{config.get('status'):8s} {folder.name}  {json.dumps(config.get('cell'))}")
    elif args.command == "audit":
        from tinylm import audit
        audit.main(args.files, write=args.write, recheck=args.recheck)
    elif args.command == "list":
        catalog.show(args.what)
    elif args.command == "new":
        folder = Path(args.root) / args.question
        if folder.exists():
            raise SystemExit(f"{folder} already exists")
        folder.mkdir(parents=True)
        title = args.question.split("/")[-1].replace("_", " ").capitalize()
        (folder / "README.md").write_text(TEMPLATE_README.format(title=title))
        (folder / "experiment.py").write_text(TEMPLATE_EXPERIMENT.format(title=title))
        print(f"created {folder}/README.md and experiment.py")


if __name__ == "__main__":
    main()
