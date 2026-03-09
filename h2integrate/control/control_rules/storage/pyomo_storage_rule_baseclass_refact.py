import pyomo.environ as pyo
from attrs import field, define
from pyomo.network import Port

from h2integrate.core.utilities import BaseConfig
from h2integrate.core.validators import gt_zero, range_val


@define(kw_only=True)
class PyomoStorageRuleBaseConfig(BaseConfig):
    commodity: str = field()
    commodity_rate_units: str = field()

    max_capacity: float = field(validator=gt_zero)

    min_charge_fraction: float = field(default=0.1, validator=range_val(0, 1))
    max_charge_fraction: float = field(default=0.9, validator=range_val(0, 1))

    charge_efficiency: float = field(default=0.938, validator=range_val(0, 1))
    discharge_efficiency: float = field(default=0.938, validator=range_val(0, 1))


class PyomoRuleStorageBaseclass:
    """Class defining Pyomo rules for the optimized dispatch for load following
    for generic commodity storage components.

    Args:
        commodity_info (dict): Dictionary of commodity information. This must contain the keys
            "commodity_name" and "commodity_storage_units".
        pyomo_model (pyo.ConcreteModel): Externally defined Pyomo model that works as the base
            model that this class builds off of.
        index_set (pyo.Set):  Externally defined Pyomo index set for time steps. This should be
            consistent with the forecast horizon of the optimization problem.
        round_digits (int): Number of digits to round to in the Pyomo model.
        block_set_name (str, optional): Name of the block set (model variables).
            Defaults to "storage".
    """

    def __init__(
        self,
        commodity_info: dict,
        pyomo_model: pyo.ConcreteModel,
        index_set: pyo.Set,
        round_digits: int,
        time_duration: float,
        block_set_name: str = "storage",
    ):
        # self.commodity_name = commodity_info["commodity_name"]
        # self.commodity_storage_units = commodity_info["commodity_storage_units"]
        # self.config = PyomoStorageRuleBaseConfig.from_dict(
        #     merge_shared_inputs(self.options["tech_config"]["model_inputs"], "dispatch_rule"),
        #     strict=False,
        #     additional_cls_name=self.__class__.__name__,
        # )
        # Set the number of digits to round to in the Pyomo model
        self.round_digits = round_digits
        # Set the block set name and commodity information
        self.block_set_name = block_set_name
        # Commodity information, this will be used to define variable and parameter
        #   names and units in the Pyomo model
        self.commodity_name = commodity_info["commodity_name"]
        self.commodity_storage_units = commodity_info["commodity_storage_units"]
        # This loads the currency unit definition into pyomo
        pyo.units.load_definitions_from_strings(["USD = [currency]"])

        # The Pyomo model that this class builds off of, where all of the variables, parameters,
        #   constraints, and ports will be added to.
        self.model = pyomo_model
        # Set of time steps for the optimization problem, this will be used to define the Pyomo
        #   blocks for the dispatch model. This is where the internal variables, parameters,
        #   constraints, and ports are defined for the storage dispatch model in the
        #   dispatch_block_rule_function.
        self.blocks = pyo.Block(index_set, rule=self.dispatch_block_rule_function)

        # Add the blocks to the Pyomo model with the specified block set name.
        self.model.__setattr__(self.block_set_name, self.blocks)
        # Set time steps for pyomo model. 1.0 here means that the time step is 1 hour.
        #   The units of this are in hours, so half an hour would be 0.5, etc.
        self.time_duration = [time_duration] * len(self.blocks.index_set())

    def dispatch_block_rule_function(self, pyomo_model: pyo.ConcreteModel, tech_name: str):
        """
        Creates and initializes pyomo dispatch model components for a specific technology.

        This method sets up all model elements (parameters, variables, constraints,
        and ports) associated with a technology block within the dispatch model.
        It is typically called in the setup_pyomo() method of the PyomoControllerBaseClass.

        Args:
            pyomo_model (pyo.ConcreteModel): The Pyomo model to which the technology
                components will be added.
            tech_name (str): The name or key identifying the technology (e.g., "battery",
                "electrolyzer") for which model components are created.
        """
        # Parameters
        self._create_parameters(pyomo_model, tech_name)
        # Variables
        self._create_variables(pyomo_model, tech_name)
        # Constraints
        self._create_constraints(pyomo_model, tech_name)
        # Ports
        self._create_ports(pyomo_model, tech_name)

    def _create_parameters(self, pyomo_model: pyo.ConcreteModel, t):
        """Create storage-related parameters in the Pyomo model.

        This method defines key storage parameters such as capacity limits,
        state-of-charge (SOC) bounds, efficiencies, and time duration for each
        time step.

        Args:
            pyomo_model (pyo.ConcreteModel): Pyomo model instance representing
                the storage system.
            t: Time index or iterable representing time steps (unused in this method).
        """
        ##################################
        # Storage Parameters             #
        ##################################
        pyomo_model.time_duration = pyo.Param(
            doc=pyomo_model.name + " time step [hour]",
            default=1.0,
            within=pyo.NonNegativeReals,
            mutable=True,
            units=pyo.units.hr,
        )
        pyomo_model.minimum_storage = pyo.Param(
            doc=pyomo_model.name
            + " minimum storage rating ["
            + self.config.commodity_rate_units
            + "]",
            default=0.0,
            within=pyo.NonNegativeReals,
            mutable=True,
            units=eval("pyo.units." + self.config.commodity_rate_units),
        )
        pyomo_model.maximum_storage = pyo.Param(
            doc=pyomo_model.name
            + " maximum storage rating ["
            + self.config.commodity_rate_units
            + "]",
            within=pyo.NonNegativeReals,
            mutable=True,
            units=eval("pyo.units." + self.config.commodity_rate_units),
        )
        pyomo_model.minimum_soc = pyo.Param(
            doc=pyomo_model.name + " minimum state-of-charge [-]",
            default=self.config.min_charge_fraction,
            within=pyo.PercentFraction,
            mutable=True,
            units=pyo.units.dimensionless,
        )
        pyomo_model.maximum_soc = pyo.Param(
            doc=pyomo_model.name + " maximum state-of-charge [-]",
            default=self.config.max_charge_fraction,
            within=pyo.PercentFraction,
            mutable=True,
            units=pyo.units.dimensionless,
        )

        ##################################
        # Efficiency Parameters          #
        ##################################
        pyomo_model.charge_efficiency = pyo.Param(
            doc=pyomo_model.name + " Charging efficiency [-]",
            default=self.config.charge_efficiency,
            within=pyo.PercentFraction,
            mutable=True,
            units=pyo.units.dimensionless,
        )
        pyomo_model.discharge_efficiency = pyo.Param(
            doc=pyomo_model.name + " discharging efficiency [-]",
            default=self.config.discharge_efficiency,
            within=pyo.PercentFraction,
            mutable=True,
            units=pyo.units.dimensionless,
        )
        ##################################
        # Capacity Parameters            #
        ##################################

        pyomo_model.capacity = pyo.Param(
            doc=pyomo_model.name + " capacity [" + self.config.commodity_rate_units + "]",
            default=self.config.max_capacity,
            within=pyo.NonNegativeReals,
            mutable=True,
            units=eval("pyo.units." + self.config.commodity_rate_units),
        )

    def _create_variables(self, pyomo_model: pyo.ConcreteModel, t):
        """Create storage-related decision variables in the Pyomo model.

        This method defines binary and continuous variables representing
        charging/discharging modes, energy flows, and state-of-charge.

        Args:
            pyomo_model (pyo.ConcreteModel): Pyomo model instance representing
                the storage system.
            t: Time index or iterable representing time steps (unused in this method).
        """
        ##################################
        # Variables                      #
        ##################################
        pyomo_model.is_charging = pyo.Var(
            doc="1 if " + pyomo_model.name + " is charging; 0 Otherwise [-]",
            domain=pyo.Binary,
            units=pyo.units.dimensionless,
        )
        pyomo_model.is_discharging = pyo.Var(
            doc="1 if " + pyomo_model.name + " is discharging; 0 Otherwise [-]",
            domain=pyo.Binary,
            units=pyo.units.dimensionless,
        )

        pyomo_model.soc0 = pyo.Var(
            doc=pyomo_model.name + " initial state-of-charge at beginning of period[-]",
            domain=pyo.PercentFraction,
            bounds=(pyomo_model.minimum_soc, pyomo_model.maximum_soc),
            units=pyo.units.dimensionless,
        )
        pyomo_model.soc = pyo.Var(
            doc=pyomo_model.name + " state-of-charge at end of period [-]",
            domain=pyo.PercentFraction,
            bounds=(pyomo_model.minimum_soc, pyomo_model.maximum_soc),
            units=pyo.units.dimensionless,
        )
        pyomo_model.charge_commodity = pyo.Var(
            doc=self.config.commodity
            + " into "
            + pyomo_model.name
            + " ["
            + self.config.commodity_rate_units
            + "]",
            domain=pyo.NonNegativeReals,
            units=eval("pyo.units." + self.config.commodity_rate_units),
        )
        pyomo_model.discharge_commodity = pyo.Var(
            doc=self.config.commodity
            + " out of "
            + pyomo_model.name
            + " ["
            + self.config.commodity_rate_units
            + "]",
            domain=pyo.NonNegativeReals,
            units=eval("pyo.units." + self.config.commodity_rate_units),
        )

    def _create_constraints(self, pyomo_model: pyo.ConcreteModel, t):
        """Create operational and state-of-charge constraints for storage.

        This method defines constraints that enforce:
        - Mutual exclusivity between charging and discharging.
        - Upper and lower bounds on charge/discharge flows.
        - The state-of-charge balance over time.

        Args:
            pyomo_model (pyo.ConcreteModel): Pyomo model instance representing
                the storage system.
            t: Time index or iterable representing time steps (unused in this method).
        """
        ##################################
        # Charging Constraints           #
        ##################################
        # Charge commodity bounds
        pyomo_model.charge_commodity_ub = pyo.Constraint(
            doc=pyomo_model.name + " charging storage upper bound",
            expr=pyomo_model.charge_commodity
            <= pyomo_model.maximum_storage * pyomo_model.is_charging,
        )
        pyomo_model.charge_commodity_lb = pyo.Constraint(
            doc=pyomo_model.name + " charging storage lower bound",
            expr=pyomo_model.charge_commodity
            >= pyomo_model.minimum_storage * pyomo_model.is_charging,
        )
        # Discharge commodity bounds
        pyomo_model.discharge_commodity_lb = pyo.Constraint(
            doc=pyomo_model.name + " Discharging storage lower bound",
            expr=pyomo_model.discharge_commodity
            >= pyomo_model.minimum_storage * pyomo_model.is_discharging,
        )
        pyomo_model.discharge_commodity_ub = pyo.Constraint(
            doc=pyomo_model.name + " Discharging storage upper bound",
            expr=pyomo_model.discharge_commodity
            <= pyomo_model.maximum_storage * pyomo_model.is_discharging,
        )
        # Storage packing constraint
        pyomo_model.charge_discharge_packing = pyo.Constraint(
            doc=pyomo_model.name + " packing constraint for charging and discharging binaries",
            expr=pyomo_model.is_charging + pyomo_model.is_discharging <= 1,
        )

        ##################################
        # SOC Inventory Constraints      #
        ##################################

        def soc_inventory_rule(m):
            return m.soc == (
                m.soc0
                + m.time_duration
                * (
                    m.charge_efficiency * m.charge_commodity
                    - (1 / m.discharge_efficiency) * m.discharge_commodity
                )
                / m.capacity
            )

        # Storage State-of-charge balance
        pyomo_model.soc_inventory = pyo.Constraint(
            doc=pyomo_model.name + " state-of-charge inventory balance",
            rule=soc_inventory_rule,
        )

    def _create_ports(self, pyomo_model: pyo.ConcreteModel, t):
        """Create Pyomo ports for connecting the storage component.

        Ports are used to connect inflows and outflows of the storage system
        (e.g., charging and discharging commodities) to the overall Pyomo model.

        Args:
            pyomo_model (pyo.ConcreteModel): Pyomo model instance representing
                the storage system.
            t: Time index or iterable representing time steps (unused in this method).
        """
        ##################################
        # Ports                          #
        ##################################
        pyomo_model.port = Port()
        pyomo_model.port.add(pyomo_model.charge_commodity)
        pyomo_model.port.add(pyomo_model.discharge_commodity)
