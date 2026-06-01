import subprocess
import sys


def test_cli_help_lists_only_public_commands() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "pinn_schedule_demo.cli", "--help"],
        check=True,
        capture_output=True,
        text=True,
    )
    help_text = result.stdout.lower()
    forbidden = "smo" + "ke"
    assert "{run,plot}" in help_text
    assert forbidden not in help_text
