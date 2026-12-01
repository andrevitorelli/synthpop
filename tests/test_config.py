import copy
from pathlib import Path

import pytest
import yaml

from synthpop.config import ConfigError, config_from_dict, load_config

DEFAULT = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


@pytest.fixture
def raw():
    with open(DEFAULT) as fh:
        return yaml.safe_load(fh)


def test_load_default():
    cfg = load_config(DEFAULT)
    assert cfg.environment.dz_slice == pytest.approx(0.1)
    assert cfg.environment.r_smooth == pytest.approx(3.0)
    assert cfg.model.n_components == 30
    assert cfg.cosmology.name == "Planck18"
    assert isinstance(cfg.selection.mag_limit_i, float)


def test_hash_stable_and_sensitive(raw):
    a = config_from_dict(raw)
    b = config_from_dict(copy.deepcopy(raw))
    assert a.hash == b.hash
    assert len(a.short_hash) == 12
    raw["environment"]["r_smooth"] = 4.0
    assert config_from_dict(raw).hash != a.hash


def test_int_accepted_for_float(raw):
    raw["environment"]["r_smooth"] = 3
    assert config_from_dict(raw).environment.r_smooth == 3.0


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("environment", "nside", 1000),  # not a power of two
        ("environment", "dz_slice", -0.1),
        ("environment", "r_smooth", "3"),  # wrong type
        ("selection", "mag_bright_i", 30.0),  # brighter limit fainter than faint limit
        ("selection", "fit_mag_limit_i", 22.5),  # fit sample must reach the sampling limit
        ("model", "n_components", 0),
        ("model", "n_components", True),  # bool is not an int here
    ],
)
def test_invalid_values(raw, section, key, value):
    raw[section][key] = value
    with pytest.raises(ConfigError):
        config_from_dict(raw)


def test_unknown_and_missing_keys(raw):
    bad = copy.deepcopy(raw)
    bad["model"]["n_compnents"] = 10
    with pytest.raises(ConfigError, match="unknown"):
        config_from_dict(bad)
    bad = copy.deepcopy(raw)
    del bad["environment"]["nside"]
    with pytest.raises(ConfigError, match="missing"):
        config_from_dict(bad)
