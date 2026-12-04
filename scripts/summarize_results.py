"""Summarize completed experiment records without training."""
from _bootstrap import bootstrap

bootstrap()
from histoddpm.summarize import main


if __name__ == "__main__":
    main()
