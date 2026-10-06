from sps.config import load_config
from sps.preflight import preflight


def test_smoke_preflight_has_no_external_requirements():
    status = preflight(load_config("configs/smoke.yaml"))
    assert status["missing"] == []
