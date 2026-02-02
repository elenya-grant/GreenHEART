from attrs import field, define

from h2integrate.core.utilities import BaseConfig, merge_shared_inputs
from h2integrate.core.model_baseclasses import PerformanceModelBaseClass


@define(kw_only=True)
class SimpleGenericStorageConfig(BaseConfig):
    commodity_name: str = field()
    commodity_units: str = field()  # TODO: update to commodity_rate_units


class SimpleGenericStorage(PerformanceModelBaseClass):
    """
    Simple generic storage model.
    """

    def setup(self):
        n_timesteps = self.options["plant_config"]["plant"]["simulation"]["n_timesteps"]
        self.config = SimpleGenericStorageConfig.from_dict(
            merge_shared_inputs(self.options["tech_config"]["model_inputs"], "performance"),
            strict=False,
        )
        self.commodity = self.config.commodity_name
        self.commodity_rate_units = self.config.commodity_units
        self.commodity_amount_units = f"({self.config.commodity_units})*h"

        super().setup()

        self.add_input(
            f"{self.commodity}_in", val=0.0, shape=n_timesteps, units=self.commodity_rate_units
        )

    def compute(self, inputs, outputs):
        pass
