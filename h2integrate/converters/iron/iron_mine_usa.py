from attrs import field, define

from h2integrate.core.utilities import BaseConfig, merge_shared_inputs
from h2integrate.core.validators import gte_zero
from h2integrate.core.model_baseclasses import PerformanceModelBaseClass


@define(kw_only=True)
class USAIronMinePerformanceConfig(BaseConfig):
    diesel_usage_ratio: float = field(validator=gte_zero)  # gal/long ton of iron ore
    gasoline_usage_ratio: float = field(validator=gte_zero)  # gal/long ton of iron ore
    electricity_usage_ratio: float = field(validator=gte_zero)
    crude_ore_usage_ratio: float = field(validator=gte_zero)


class USAIronMinePerformance(PerformanceModelBaseClass):
    _time_step_bounds = (
        3600,
        3600,
    )  # (min, max) time step lengths (in seconds) compatible with this model
    _control_classifier = "dispatchable"

    def initialize(self):
        super().initialize()
        self.commodity = "iron_ore"
        self.commodity_rate_units = "t/h"
        self.commodity_amount_units = "t"

    def setup(self):
        super().setup()
        self.config = USAIronMinePerformanceConfig.from_dict(
            merge_shared_inputs(self.options["tech_config"]["model_inputs"], "performance"),
            strict=True,
            additional_cls_name=self.__class__.__name__,
        )

        self.add_input("diesel_in", units="gal")
