"""What every test session in the repo starts with, whichever directories it collects."""

import pytest


@pytest.fixture(scope="session", autouse=True)
def _inductor_fixes():
    """What a worker installs as it starts (`install_inductor_fixes`), before the session's first
    test: tests build engines and compile in this process, as a worker does, in test/ and in
    mstar/model/*/tests alike. The compile pool only where a worker would start it, with a GPU."""
    import torch

    from mstar.platforms.compile import install_inductor_fixes

    install_inductor_fixes(compile_pool=torch.cuda.is_available())
