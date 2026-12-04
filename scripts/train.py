"""Train a DDPM."""
from _bootstrap import bootstrap

bootstrap()
from histoddpm.train import main


if __name__ == "__main__":
    main()
