"""Top-level CLI: `dserve up | serve | down | status`."""

from pathlib import Path

import click

from dserve.config import load_config


@click.group()
def main() -> None:
    pass


@main.command()
@click.argument("config_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
def up(config_path: Path) -> None:
    config = load_config(config_path)
    click.echo(config)


@main.command()
@click.argument("config_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
def serve(config_path: Path) -> None:
    config = load_config(config_path)
    from dserve.cluster import healthcheck, init_cluster, world_info

    group = init_cluster(config)
    healthcheck(group)
    click.echo(world_info(group))


@main.command()
def status() -> None:
    raise NotImplementedError("see plan 08")


@main.command()
def down() -> None:
    raise NotImplementedError("see plan 08")
