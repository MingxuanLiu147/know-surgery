"""Installed CLI for knowledge updates, evaluation, the workbench and shared Skills."""

import argparse
import sys


def _help():
    parser = argparse.ArgumentParser(
        prog="know-surgery",
        description=__doc__,
        epilog="Full Hydra syntax: know-surgery operation=edit experiment=... [--cfg job | --preflight | --reviewed-config HASH].",
    )
    subs = parser.add_subparsers(title="commands")
    for name, description in {
        "edit": "Edit facts, including a single inline prompt and target",
        "inject": "Inject knowledge from a local dataset or inline fact",
        "unlearn": "Unlearn a forget set with a retention set",
        "eval": "Evaluate a checkpoint with a native evaluator",
        "serve": "Start the WebUI backend (default port 7860)",
        "doctor": "Diagnose local dependencies, resources and hardware",
        "list": "Browse models, methods, datasets and recipes",
        "agent": "Run the agent workflow",
        "export-skills": "Export the 19 shared Skills",
    }.items():
        subs.add_parser(name, help=description)
    parser.print_help()


def _serve(argv):
    parser = argparse.ArgumentParser(
        prog="know-surgery serve", description="Start the Know-Surgery WebUI."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--reload", action="store_true")
    options = parser.parse_args(argv)
    try:
        import uvicorn
    except ImportError:
        parser.error("Install know-surgery[webui] to start the WebUI.")
    uvicorn.run(
        "webui.backend.app:app",
        host=options.host,
        port=options.port,
        reload=options.reload,
    )
    return 0


def main(argv: list[str] | None = None) -> int | None:
    """Dispatch short commands while passing legacy Hydra arguments to the same router."""
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv in (["--help"], ["-h"]):
        _help()
        return 0
    command, rest = argv[0], argv[1:]
    if command == "agent":
        from know_surgery.agent import main as agent_main

        return agent_main(rest)
    if command == "export-skills":
        from know_surgery.skill_export import main as export_main

        return export_main(rest)
    if command == "list":
        from know_surgery.catalog import main as list_main

        return list_main(rest)
    if command == "doctor":
        from know_surgery.doctor import main as doctor_main

        return doctor_main(rest)
    if command == "serve":
        return _serve(rest)
    if command in {"edit", "inject", "unlearn", "eval"}:
        from hydra.errors import HydraException
        from omegaconf.errors import OmegaConfBaseException

        try:
            if command == "eval":
                from know_surgery.eval_command import main as eval_main

                return eval_main(rest)
            from know_surgery.commands import operation_main

            return operation_main(
                "unlearning" if command == "unlearn" else command, rest
            )
        except (HydraException, OmegaConfBaseException, ValueError, OSError) as exc:
            print(f"know-surgery {command}: {exc}", file=sys.stderr)
            return 2
    from surgery import main as surgery_main

    surgery_main(argv, command_prefix=["know-surgery"])
