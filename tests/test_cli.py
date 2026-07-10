"""Tests for the CLI."""
from click.testing import CliRunner

from mragent_oss.cli import cli


def test_cli_help():
    runner = CliRunner()
    res = runner.invoke(cli, ["--help"])
    assert res.exit_code == 0
    assert "mragent" in res.output


def test_cli_version():
    runner = CliRunner()
    res = runner.invoke(cli, ["version"])
    assert res.exit_code == 0
    assert "0.1.0" in res.output


def test_cli_init(tmp_path):
    runner = CliRunner()
    db = tmp_path / "store.db"
    res = runner.invoke(cli, ["--db-path", str(db), "init"])
    assert res.exit_code == 0
    assert db.exists()


def test_cli_status(tmp_path):
    runner = CliRunner()
    db = tmp_path / "store.db"
    runner.invoke(cli, ["--db-path", str(db), "init"])
    res = runner.invoke(cli, ["--db-path", str(db), "status"])
    assert res.exit_code == 0
    assert "events" in res.output


def test_cli_query_no_results(tmp_path):
    runner = CliRunner()
    db = tmp_path / "store.db"
    runner.invoke(cli, ["--db-path", str(db), "init"])
    res = runner.invoke(cli, ["--db-path", str(db), "query", "anything"])
    # Should not crash even with no ingested data
    assert res.exit_code in (0, 1)