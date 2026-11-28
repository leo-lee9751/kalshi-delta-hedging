"""Run the device CLI with the preview's optional local pairing directory."""
import os
from pathlib import Path
import runpy


def configure_state():
    state_dir = os.environ.get('WORDLINK_STATE_DIR')
    if state_dir:
        import pymobiledevice3.common
        pymobiledevice3.common._HOMEFOLDER = Path(state_dir)


def main():
    configure_state()
    runpy.run_module('pymobiledevice3', run_name='__main__')


if __name__ == '__main__':
    main()
