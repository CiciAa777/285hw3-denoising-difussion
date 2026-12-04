"""Run one explicitly selected historical experiment driver."""
import argparse
import importlib
import sys

from _bootstrap import bootstrap


EXPERIMENTS = {
    "progression-lr": "histoddpm.study",
    "resolution": "histoddpm.resolution_study",
    "noise-schedule": "histoddpm.schedule_study",
    "capacity": "histoddpm.capacity_study",
    "dropout": "histoddpm.dropout_study",
    "timesteps": "histoddpm.timesteps_study",
    "followup": "histoddpm.followup_study",
}


def main():
    bootstrap()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=EXPERIMENTS,
                        help="Additional arguments are forwarded to the selected driver")
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        parser.print_help()
        return
    args = parser.parse_args(sys.argv[1:2])
    sys.argv = [sys.argv[0], *sys.argv[2:]]
    importlib.import_module(EXPERIMENTS[args.experiment]).main()


if __name__ == "__main__":
    main()
