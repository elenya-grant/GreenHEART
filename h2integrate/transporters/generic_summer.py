import openmdao.api as om
from attrs import field, define

from h2integrate.core.utilities import BaseConfig, merge_shared_inputs
from h2integrate.core.validators import contains


@define(kw_only=True)
class GenericSummerPerformanceConfig(BaseConfig):
    """Configuration class for a generic summer for commodities or feedstocks.

    Attributes:
        commodity (str): name of commodity/feedstock type
        commodity_units (str): units of commodity/feedstock profile
        operation_mode (str): either "production" or "consumption" to determine input/output naming
    """

    commodity: str = field(converter=(str.lower, str.strip))
    commodity_rate_units: str = field()
    commodity_amount_units: str = field()
    operation_mode: str = field(
        default="production",
        converter=(str.lower, str.strip),
        validator=contains(["production", "consumption"]),
    )


class GenericSummerPerformanceModel(om.ExplicitComponent):
    """
    Sum the production or consumption profile of some commodity from a single source.
    """

    def initialize(self):
        self.options.declare("driver_config", types=dict)
        self.options.declare("plant_config", types=dict)
        self.options.declare("tech_config", types=dict)

    def setup(self):
        self.config = GenericSummerPerformanceConfig.from_dict(
            merge_shared_inputs(self.options["tech_config"]["model_inputs"], "performance")
        )

        n_timesteps = int(self.options["plant_config"]["plant"]["simulation"]["n_timesteps"])
        dt = self.options["plant_config"]["plant"]["simulation"]["dt"]
        plant_life = int(self.options["plant_config"]["plant"]["plant_life"])
        hours_per_year = 8760
        # hours simulated is the number of hours in a simulation
        hours_simulated = (dt / 3600) * n_timesteps
        # fraction_of_year_simulated is the ratio of simulation length to length of year
        # and may be used to estimate annual performance from simulation performance
        self.fraction_of_year_simulated = hours_simulated / hours_per_year

        self.add_input(
            f"{self.config.commodity}_in",
            val=0.0,
            shape=n_timesteps,
            units=self.config.commodity_rate_units,
        )

        if self.config.operation_mode == "consumption":
            self.add_output(
                f"total_{self.config.commodity}_consumed",
                val=0.0,
                # shape=plant_life,
                units=self.config.commodity_amount_units,
            )
            self.add_output(
                f"annual_{self.config.commodity}_consumed",
                val=0.0,
                shape=plant_life,
                units=f"{self.config.commodity_amount_units}/yr",
            )

        else:  # production mode (default)
            self.add_output(
                f"total_{self.config.commodity}_produced",
                val=0.0,
                # shape=1,
                units=self.config.commodity_amount_units,
            )
            self.add_output(
                f"annual_{self.config.commodity}_produced",
                val=0.0,
                shape=plant_life,
                units=f"{self.config.commodity_amount_units}/yr",
            )

    def compute(self, inputs, outputs):
        if self.config.operation_mode == "consumption":
            outputs[f"total_{self.config.commodity}_consumed"] = sum(
                inputs[f"{self.config.commodity}_in"]
            )
            outputs[f"annual_{self.config.commodity}_consumed"] = sum(
                inputs[f"{self.config.commodity}_in"]
            ) * (1 / self.fraction_of_year_simulated)
        else:  # production mode (default)
            outputs[f"total_{self.config.commodity}_produced"] = sum(
                inputs[f"{self.config.commodity}_in"]
            )
            outputs[f"annual_{self.config.commodity}_produced"] = sum(
                inputs[f"{self.config.commodity}_in"]
            ) * (1 / self.fraction_of_year_simulated)
