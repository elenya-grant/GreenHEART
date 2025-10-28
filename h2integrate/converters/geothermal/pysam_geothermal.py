import PySAM.Geothermal as Geothermal
from attrs import field, define

from h2integrate.core.utilities import BaseConfig
from h2integrate.core.validators import contains


@define
class PYSAMGeothermalPerformanceModelDesignConfig(BaseConfig):
    """Configuration class for design parameters of the geothermal plant.
        PYSAMGeothermalPerformanceModel which uses the Geothermal module
        available in PySAM. PySAM documentation can be found
        `here <https://nrel-pysam.readthedocs.io/en/main/modules/Geothermal.html>`__


    Attributes:
        pv_capacity_kWdc (float): Required, DC system capacity in kW-dc.
        create_model_from (str):
            - 'default': instantiate Geothermal model from the default config 'config_name'
            - 'new': instantiate new Geothermal model (default). Requires pysam_options.
        config_name (str,optional): PySAM.Geothermal configuration name.
            Defaults to 'GeothermalPowerSingleOwner'. Only used if create_model_from='default'.
        pysam_options (dict, optional): dictionary of Geothermal input parameters with
            top-level keys corresponding to the different Geothermal variable groups.
            (please refer to Geothermal documentation
            `here <https://nrel-pysam.readthedocs.io/en/main/modules/Geothermal.html>`__
            )

    """

    pv_capacity_kWdc: float = field()

    create_model_from: str = field(
        default="new", validator=contains(["default", "new"]), converter=(str.strip, str.lower)
    )

    config_name: str = field(
        default="GeothermalPowerSingleOwner",
        validator=contains(
            [
                "GeothermalPowerAllEquityPartnershipFlip",
                "GeothermalPowerLeveragedPartnershipFlip",
                "GeothermalPowerMerchantPlant",
                "PVWattsMerchantPlant",
                "GeothermalPowerNone",
                "GeothermalPowerSaleLeaseback",
                "GeothermalPowerSingleOwner",
            ]
        ),
    )

    pysam_options: dict = field(default={})

    def __attrs_post_init__(self):
        if self.create_model_from == "new" and not bool(self.pysam_options):
            msg = (
                "To create a new Geothermal object, please provide a dictionary "
                "of Pvwattsv8 design variables for the 'pysam_options' key."
            )
            raise ValueError(msg)

        self.check_pysam_options()

    def check_pysam_options(self):
        """Checks that top-level keys of pysam_options dictionary are valid and that
        system capacity is not given in pysam_options.

        Raises:
           ValueError: if top-level keys of pysam_options are not valid.
           ValueError: if system_capacity is provided in pysam_options["SystemDesign"]
        """

        valid_groups = [
            "GeoHourly",
            "AdjustmentFactors",
        ]
        if bool(self.pysam_options):
            invalid_groups = [k for k, v in self.pysam_options.items() if k not in valid_groups]
            if len(invalid_groups) > 0:
                msg = (
                    f"Invalid group(s) found in pysam_options: {invalid_groups}. "
                    f"Valid groups are: {valid_groups}."
                )
                raise ValueError(msg)
            if self.pysam_options.get("SystemDesign", {}).get("system_capacity", None) is not None:
                msg = (
                    "Please do not specify system_capacity in the pysam_options dictionary. "
                    "The solar-PV capacity (in kW-dc) should be set with the 'pv_capacity_kWdc' "
                    "performance parameter."
                )
                raise ValueError(msg)
        return

    def create_input_dict(self):
        """Create dictionary of inputs to over-write the default values
            associated with the specified PVWatts configuration.

        Returns:
           dict: dictionary of SystemDesign and SolarResource parameters from user-input.
        """

        full_dict = self.as_dict()
        design_cols = ["dc_ac_ratio", "tilt"]
        design_dict = {k: v for k, v in full_dict.items() if k in design_cols and v is not None}
        return {"SystemDesign": design_dict}


if __name__ == "__main__":
    plant = Geothermal.default("GeothermalPowerSingleOwner")
