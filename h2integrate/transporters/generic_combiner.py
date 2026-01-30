import openmdao.api as om
from attrs import field, define

from h2integrate.core.utilities import BaseConfig, merge_shared_inputs


@define(kw_only=True)
class GenericCombinerPerformanceConfig(BaseConfig):
    """Configuration class for a generic combiner.

    Attributes:
        commodity (str): name of commodity type
        commodity_rate_units (str): units of commodity production profile
        commodity_amount_units (str): units of commodity
        in_streams (int): how many inflow streams will be connected, defaults to 2
    """

    commodity: str = field(converter=(str.lower, str.strip))
    commodity_rate_units: str = field()
    commodity_amount_units: str = field()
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

        n_timesteps = int(self.options["plant_config"]["plant"]["simulation"]["n_timesteps"])
        plant_life = int(self.options["plant_config"]["plant"]["plant_life"])

        for i in range(1, self.config.in_streams + 1):
            self.add_input(
                f"{self.config.commodity}_in{i}",
                val=0.0,
                shape=n_timesteps,
                units=self.config.commodity_rate_units,
            )
            self.add_input(
                f"{self.config.commodity}_capacity_factor{i}",
                val=0.0,
                shape=plant_life,
                units="unitless",
            )
            self.add_input(
                f"rated_{self.config.commodity}_production{i}",
                val=0.0,
                shape=1,
                units=self.config.commodity_rate_units,
            )
            self.add_input(
                f"annual_{self.config.commodity}_produced{i}",
                val=0.0,
                shape=plant_life,
                units=f"({self.config.commodity_amount_units})/year",
            )
            self.add_input(
                f"total_{self.config.commodity}_produced{i}",
                val=0.0,
                units=self.config.commodity_amount_units,
            )

        self.add_output(
            f"{self.config.commodity}_out",
            val=0.0,
            shape=n_timesteps,
            units=self.config.commodity_rate_units,
        )
        self.add_output(
            f"{self.config.commodity}_capacity_factor",
            val=0.0,
            shape=plant_life,
            units="unitless",
        )
        self.add_output(
            f"rated_{self.config.commodity}_production",
            val=0.0,
            shape=1,
            units=self.config.commodity_rate_units,
        )
        self.add_output(
            f"annual_{self.config.commodity}_produced",
            val=0.0,
            shape=plant_life,
            units=f"({self.config.commodity_amount_units})/year",
        )
        self.add_output(
            f"total_{self.config.commodity}_produced",
            val=0.0,
            units=self.config.commodity_amount_units,
        )

    def compute(self, inputs, outputs):
        commodity_profile_out = 0.0
        commodity_total_out = 0.0
        annual_commodity_out = 0.0
        rated_commodity_out = 0.0
        weighted_capacity_factor = 0.0
        for key, value in inputs.items():
            if "_in" in key:
                commodity_profile_out = commodity_profile_out + value
            if "rated_" in key:
                rated_commodity_out = rated_commodity_out + value
            if "total_" in key:
                commodity_total_out = commodity_total_out + value
            if "annual_" in key:
                annual_commodity_out = annual_commodity_out + value
            if "_capacity_factor" in key:
                input_stream_number = key.split(f"{self.config.commodity}_capacity_factor")[-1]
                max_capacity = inputs[
                    f"rated_{self.config.commodity}_production{input_stream_number}"
                ]
                weighted_capacity_factor = weighted_capacity_factor + (max_capacity * value)

        outputs[f"{self.config.commodity}_out"] = commodity_profile_out

        outputs[f"total_{self.config.commodity}_produced"] = commodity_total_out
        outputs[f"rated_{self.config.commodity}_production"] = rated_commodity_out
        outputs[f"annual_{self.config.commodity}_produced"] = annual_commodity_out
        outputs[f"{self.config.commodity}_capacity_factor"] = (
            weighted_capacity_factor / rated_commodity_out
        )
