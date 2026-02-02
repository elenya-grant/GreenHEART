import openmdao.api as om


class PipePerformanceModel(om.ExplicitComponent):
    """
    Pass-through pipe with no losses.
    """

    def initialize(self):
        self.options.declare("plant_config", types=dict)
        self.options.declare(
            "transport_item",
            values=[
                "hydrogen",
                "co2",
                "methanol",
                "ammonia",
                "nitrogen",
                "natural_gas",
                "crude_ore",
                "wellhead_gas",
                "iron_ore",
                "reformer_catalyst",
                "water",
                "carbon",
                "lime",
                "pig_iron",
            ],
        )

    def setup(self):
        self.n_timesteps = self.options["plant_config"]["plant"]["simulation"]["n_timesteps"]
        self.dt = self.options["plant_config"]["plant"]["simulation"]["dt"]
        self.plant_life = int(self.options["plant_config"]["plant"]["plant_life"])
        self.commodity = self.options["transport_item"]

        transport_item = self.options["transport_item"]
        # self.input_name = transport_item + "_in"
        # self.output_name = transport_item + "_out"

        if transport_item == "natural_gas":
            units = "MMBtu"
        elif transport_item == "reformer_catalyst":
            units = "(m**3)"
        elif transport_item == "water":
            units = "galUS"
        elif transport_item == "co2":
            units = "kg/h"
        else:
            units = "kg/s"

        self.commodity_rate_units = units
        self.commodity_amount_units = f"({units})*h"
        variables_to_units = {
            f"annual_{self.commodity}_produced": {
                "units": f"({self.commodity_amount_units})/year",
                "shape": self.plant_life,
            },
            f"rated_{self.commodity}_production": {"units": self.commodity_rate_units, "shape": 1},
            f"total_{self.commodity}_produced": {"units": self.commodity_amount_units, "shape": 1},
            "capacity_factor": {"units": "unitless", "shape": self.plant_life},
            f"{self.commodity}": {"units": self.commodity_rate_units, "shape": self.n_timesteps},
        }
        for var_name, var_input_info in variables_to_units.items():
            if var_name != f"{self.commodity}_in":
                self.add_output(
                    f"{var_name}_out",
                    val=0.0,
                    # shape_by_conn=True,
                    # copy_shape=f"{var_name}_in",
                    shape=var_input_info["shape"],
                    units=var_input_info["units"],
                )
                self.add_input(
                    f"{var_name}_in",
                    val=0.0,
                    # shape_by_conn=True,
                    # copy_shape=f"{var_name}_out",
                    shape=var_input_info["shape"],
                    units=var_input_info["units"],
                )

    def compute(self, inputs, outputs):
        for key, value in inputs.items():
            var_basename = key.split("_in")[0]
            outputs[f"{var_basename}_out"] = value
