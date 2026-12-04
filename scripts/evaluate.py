"""Compute validation FID and Inception Score."""
from _bootstrap import bootstrap

bootstrap()
from histoddpm.evaluate import main


if __name__ == "__main__":
    main()
