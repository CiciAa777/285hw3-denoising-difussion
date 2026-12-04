"""Run the repository's CPU unit tests; does not launch GPU experiments."""
import argparse
import os
import unittest

from _bootstrap import bootstrap


def main():
    root = bootstrap()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pattern", default="test_*.py")
    args = parser.parse_args()
    os.chdir(root)
    suite = unittest.defaultTestLoader.discover(str(root/"tests"), pattern=args.pattern,
                                              top_level_dir=str(root))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(not result.wasSuccessful())


if __name__ == "__main__":
    main()
