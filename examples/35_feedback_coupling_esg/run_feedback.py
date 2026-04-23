import os
from pathlib import Path

from h2integrate.core.h2integrate_model import H2IntegrateModel


os.chdir(Path(__file__).parent)

# Create an H2I model
h2i = H2IntegrateModel("feedback.yaml")

h2i.setup()

# load is 100 MW
load_mw = 100
h2i.prob.set_val("electrical_load_demand.electricity_demand", load_mw, units="MW")
h2i.prob.set_val("grid_buy.interconnection_size", load_mw * 1e3, units="MW")
# Run the model
h2i.run()

from_grid = h2i.prob.get_val("grid_buy.electricity_out", units="MW")  # electricity_bought
unmet_dmd = h2i.prob.get_val("electrical_load_demand.total_unmet_electricity_demand", units="GW*h")
print(f"Max bought from grid: {from_grid.max()}")
print(f"Total unmet demand: {unmet_dmd[0]:.2f} GWh")

# Post-process the results
# h2i.post_process()
