import copy

from attrs import field, define

from h2integrate.core.utilities import BaseConfig, merge_shared_inputs
from h2integrate.core.validators import gte_zero
from h2integrate.core.model_baseclasses import CostModelBaseClass


@define(kw_only=True)
class USAIronMineCostConfig(BaseConfig):
    # All below values are in USD/ton of ore
    labor: float = field(validator=gte_zero)
    diesel: float = field(validator=gte_zero)
    electricity: float = field(validator=gte_zero)
    maintenance: float = field(validator=gte_zero)
    drill_blast_consumables: float = field(validator=gte_zero)
    general_overhead: float = field(validator=gte_zero)


class USAIronMineCostComponent(CostModelBaseClass):
    _time_step_bounds = (
        3600,
        3600,
    )  # (min, max) time step lengths (in seconds) compatible with this model

    def setup(self):
        # merge inputs from performance parameters and cost parameters
        config_dict = merge_shared_inputs(
            copy.deepcopy(self.options["tech_config"]["model_inputs"]), "cost"
        )
        self.config = USAIronMineCostConfig.from_dict(
            config_dict,
            strict=True,
            additional_cls_name=self.__class__.__name__,
        )
