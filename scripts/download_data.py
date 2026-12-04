"""Download the verified Histopathology collection if needed."""
from _bootstrap import bootstrap

bootstrap()
from histoddpm.download_data import main


if __name__ == "__main__":
    main()
