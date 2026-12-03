from climate_data.aggregate.counterfactual import (
    counterfactual_area,
    counterfactual_area_task,
    counterfactual_population,
    counterfactual_population_task,
)
from climate_data.aggregate.hierarchy import (
    hierarchy,
    hierarchy_task,
)
from climate_data.aggregate.pixel import (
    pixel,
    pixel_task,
)

RUNNERS = {
    "hierarchy": hierarchy,
    "pixel": pixel,
    "counterfactual_area": counterfactual_area,
    "counterfactual_population": counterfactual_population,
}

TASK_RUNNERS = {
    "hierarchy": hierarchy_task,
    "pixel": pixel_task,
    "counterfactual_area": counterfactual_area_task,
    "counterfactual_population": counterfactual_population_task,
}
