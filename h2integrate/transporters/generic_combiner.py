import openmdao.api as om
from attrs import field, define

from h2integrate.core.utilities import BaseConfig, merge_shared_inputs


@define(kw_only=True)
class GenericCombinerPerformanceConfig(BaseConfig):
    """Configuration class for a generic combiner.

    Attributes:
        commodity (str): name of commodity type
        commodity_units (str): units of commodity production profile
        in_streams (int): how many inflow streams will be connected, defaults to 2
    """

    commodity: str = field(converter=(str.lower, str.strip))
    commodity_units: str = field()
    in_streams: int = field(default=2)


class GenericCombinerPerformanceModel(om.ExplicitComponent):
    """
    Combine any commodity or resource from multiple sources into one output without losses.

    This component is purposefully simple; a more realistic case might include
    losses or other considerations from system components.
    """

    def initialize(self):
        self.options.declare("driver_config", types=dict)
        self.options.declare("plant_config", types=dict)
        self.options.declare("tech_config", types=dict)

    def setup(self):
        self.config = GenericCombinerPerformanceConfig.from_dict(
            merge_shared_inputs(self.options["tech_config"]["model_inputs"], "performance")
        )

        self.commodity = self.config.commodity
        self.commodity_rate_units = self.config.commodity_units
        self.commodity_amount_units = f"({self.config.commodity_units})*h"

        self.n_timesteps = self.options["plant_config"]["plant"]["simulation"]["n_timesteps"]
        self.dt = self.options["plant_config"]["plant"]["simulation"]["dt"]
        self.plant_life = int(self.options["plant_config"]["plant"]["plant_life"])

        variables_to_units = {
            f"annual_{self.commodity}_produced": {
                "units": f"({self.commodity_amount_units})/year",
                "shape": self.plant_life,
            },
            f"rated_{self.commodity}_production": {"units": self.commodity_rate_units, "shape": 1},
            f"total_{self.commodity}_produced": {"units": self.commodity_amount_units, "shape": 1},
            "capacity_factor": {"units": "unitless", "shape": self.plant_life},
            f"{self.commodity}_in": {"units": self.commodity_rate_units, "shape": self.n_timesteps},
        }

        for var_name, var_input_info in variables_to_units.items():
            if var_name != f"{self.commodity}_in":
                self.add_output(
                    f"{var_name}",
                    val=0.0,
                    shape=var_input_info["shape"],
                    units=var_input_info["units"],
                )

            for i in range(1, self.config.in_streams + 1):
                self.add_input(
                    f"{var_name}{i}",
                    val=0.0,
                    shape=var_input_info["shape"],
                    units=var_input_info["units"],
                )

        self.add_output(
            f"{self.commodity}_out",
            val=0.0,
            shape=self.n_timesteps,
            units=self.commodity_rate_units,
        )

    def compute(self, inputs, outputs):
        combined_profile = 0.0
        total_capacity = 0.0
        cf_weights = 0.0
        annual_production = 0.0
        total_production = 0.0
        for key, value in inputs.items():
            if "_in" in key:
                combined_profile = combined_profile + value
            if "annual_" in key:
                annual_production = annual_production + value
            if "total_" in key:
                total_production = total_production + value
            if "rated_" in key:
                total_capacity = total_capacity + value
            if "capacity_factor" in key:
                tech_number = key.split("capacity_factor")[-1]
                weighted_cf = value * inputs[f"rated_{self.commodity}_production{tech_number}"]
                cf_weights = cf_weights + weighted_cf

        outputs[f"{self.commodity}_out"] = combined_profile
        outputs[f"annual_{self.commodity}_produced"] = annual_production
        outputs[f"total_{self.commodity}_produced"] = total_production
        outputs[f"rated_{self.commodity}_production"] = total_capacity
        outputs["capacity_factor"] = cf_weights / outputs[f"rated_{self.commodity}_production"]
