import openmdao.api as om


class CablePerformanceModel(om.ExplicitComponent):
    """
    Pass-through cable with no losses.
    """

    def initialize(self):
        self.options.declare("plant_config", types=dict)
        self.options.declare("transport_item", values=["electricity"])

    def setup(self):
        self.n_timesteps = self.options["plant_config"]["plant"]["simulation"]["n_timesteps"]
        self.dt = self.options["plant_config"]["plant"]["simulation"]["dt"]
        self.plant_life = int(self.options["plant_config"]["plant"]["plant_life"])

        # self.input_name = self.options["transport_item"] + "_in"
        # self.output_name = self.options["transport_item"] + "_out"
        self.commodity = self.options["transport_item"]
        self.commodity_rate_units = "kW"
        self.commodity_amount_units = "kW*h"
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
