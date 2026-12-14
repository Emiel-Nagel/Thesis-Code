# run_experiment.py
import hydra
from thesis_code.config_registry import Config

@hydra.main(config_path="experiments", config_name="config", execution_whitelist=("thesis_code.*",))
def run(cfg: Config) -> None:
    from thesis_code.main_pipeline import run
    run(cfg)

if __name__ == "__main__":
    run()