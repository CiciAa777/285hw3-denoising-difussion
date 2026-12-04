"""Generate images from an EMA checkpoint."""
from _bootstrap import bootstrap

bootstrap()
from histoddpm.sample import main


if __name__ == "__main__":
    main()
