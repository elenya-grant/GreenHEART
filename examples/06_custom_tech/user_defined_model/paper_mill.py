import numpy as np
import openmdao.api as om
import numpy_financial as npf
from attrs import field, define

from h2integrate.core.utilities import BaseConfig, merge_shared_inputs
from h2integrate.core.model_baseclasses import (
    CostModelBaseClass,
    CostModelBaseConfig,
    PerformanceModelBaseClass,
)


@define(kw_only=True)
class PaperMillConfig(BaseConfig):
    # electricity usage in kWh/metric tonne of paper
    electricity_usage_rate: float = field()
    # paper mill production capacity in metric tonnes of paper per hour
    rated_paper_production_tph: float = field()


class PaperMillPerformance(PerformanceModelBaseClass):
    def initialize(self):
        # Set the options
        super().initialize()

        # Define the primary commodity of your technology
        self.commodity = "paper"
        self.commodity_rate_units = "t/h"
        self.commodity_amount_units = "t"

    def setup(self):
        # Set the standardized performance model outputs,
        # defined in the PerformanceModelBaseClass
        super().setup()

        self.config = PaperMillConfig.from_dict(
            merge_shared_inputs(self.options["tech_config"]["model_inputs"], "performance")
        )

        # Define technology-specific inputs and outputs
        self.add_input(
            "electricity_in",
            val=0.0,
            shape=self.n_timesteps,
            units="MW",
            desc="Power inputted to the paper mill",
        )
        self.add_input(
            "paper_production_rate",
            val=self.config.rated_paper_production_tph,
            units="t/h",
            desc="Rated paper production of the paper mill",
        )

    def compute(self, inputs, outputs):
        # Calculate the paper produced
        paper_production = inputs["electricity_in"] * self.config.electricity_usage_rate
        # Constrain paper production to the paper plant's capacity
        outputs["paper_out"] = np.minimum(paper_production, inputs["paper_production_rate"])

        max_paper_production = inputs["paper_production_rate"] * self.n_timesteps * (self.dt / 3600)
        outputs["total_paper_produced"] = outputs["paper_out"].sum() * (self.dt / 3600)
        outputs["annual_paper_produced"] = (
            outputs["total_paper_produced"] / self.fraction_of_year_simulated
        )
        outputs["capacity_factor"] = outputs["total_paper_produced"] / max_paper_production
        outputs["rated_paper_production"] = inputs["paper_production_rate"]


@define(kw_only=True)
class PaperMillCostConfig(CostModelBaseConfig):
    cost_per_tonne: float = field()
    opex_rate: float = field()
    rated_paper_production_tph: float = field()


class PaperMillCost(CostModelBaseClass):
    def setup(self):
        self.config = PaperMillCostConfig.from_dict(
            merge_shared_inputs(self.options["tech_config"]["model_inputs"], "cost")
        )

        super().setup()
        self.add_input(
            "paper_production_rate",
            val=self.config.rated_paper_production_tph * 24,
            units="t/d",
            desc="Rated paper production of the paper mill",
        )

    def compute(self, inputs, outputs, discrete_inputs, discrete_outputs):
        # Calculate the cost of the paper mill
        print(self.config.cost_per_tonne, inputs["paper_production_rate"])
        outputs["CapEx"] = self.config.cost_per_tonne * inputs["paper_production_rate"]
        outputs["OpEx"] = self.config.opex_rate * inputs["paper_production_rate"]


class PaperMillFinance(om.ExplicitComponent):
    def initialize(self):
        self.options.declare("driver_config", types=dict)
        self.options.declare("plant_config", types=dict)
        self.options.declare("tech_config", types=dict)

    def setup(self):
        n_timesteps = self.options["plant_config"]["plant"]["simulation"]["n_timesteps"]

        self.add_input("CapEx", val=0.0, units="USD", desc="Capital expenditure")
        self.add_input("OpEx", val=0.0, units="USD/year", desc="Operational expenditure")
        self.add_input("paper", shape=n_timesteps, units="t", desc="Annual paper production")

        self.add_output(
            "LCOP",
            val=0.0,
            units="USD/t",
            desc="Levelized cost of paper production",
        )

    def compute(self, inputs, outputs):
        # Financial parameters
        project_lifetime = self.options["plant_config"]["plant"]["plant_life"]  # years
        discount_rate = self.options["tech_config"]["model_inputs"]["finance_parameters"][
            "discount_rate"
        ]  # annual discount rate

        # Calculate the annualized CapEx using the present value of an annuity formula
        annualized_CapEx = npf.pmt(discount_rate, project_lifetime, -inputs["CapEx"])

        # Total annual cost
        total_annual_cost = annualized_CapEx + inputs["OpEx"]

        # Calculate the levelized cost of paper production
        outputs["LCOP"] = total_annual_cost / np.sum(inputs["paper"])
