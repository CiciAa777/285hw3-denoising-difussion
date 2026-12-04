"""Run the small fixed-bank implementation diagnostic."""
from _bootstrap import bootstrap

bootstrap()
from histoddpm.diagnose import main


if __name__ == "__main__":
    main()
