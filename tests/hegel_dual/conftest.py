"""Accept the harness's Python -B flag when invoked via the pytest executable."""

import sys


def pytest_addoption(parser):
    parser.addoption("-B", action="store_true", dest="no_bytecode", help="Disable bytecode writes")


def pytest_configure(config):
    if config.getoption("no_bytecode"):
        previous = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        config.add_cleanup(lambda: setattr(sys, "dont_write_bytecode", previous))
