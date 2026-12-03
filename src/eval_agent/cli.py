"""CLI entry point for eval-agent (`evalctl`)."""

from __future__ import annotations

import typer

from eval_agent import __version__

app = typer.Typer(
    name="evalctl",
    help="Reliable AI agent evaluation harness built on Inspect AI.",
    no_args_is_help=True,
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"evalctl {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        callback=_version_callback,
        is_eager=True,
        help="Show the evalctl version and exit.",
    ),
) -> None:
    """eval-agent command-line interface."""
