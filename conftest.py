"""What every test session in the repo starts with, whichever directories it collects."""

import pytest


@pytest.fixture(scope="session", autouse=True)
def _inductor_fixes():
    """What `EngineManager.build` installs before it loads a node (`install_inductor_fixes`),
    before the session's first test: tests also build engines and compile in this process without
    one, in test/ and in mstar/model/*/tests alike. The compile pool only where a worker would
    start it, with a GPU. A rank a test spawns starts without these and installs them itself."""
    import torch

    from mstar.platforms.compile import install_inductor_fixes

    install_inductor_fixes(compile_pool=torch.cuda.is_available())
