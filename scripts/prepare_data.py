"""Verify images and prepare the fixed dataset split."""
from _bootstrap import bootstrap

bootstrap()
from histoddpm.data import main


if __name__ == "__main__":
    main()
