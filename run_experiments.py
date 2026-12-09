# run_experiment.py
import hydra
from thesis_code.config_registry import Config      # also registers the root config

@hydra.main(config_path="experiments", config_name="config", version_base=None)
def run(cfg: Config) -> None:
    from thesis_code.pipeline import run   # importing it imports all registrations
    run(cfg)

if __name__ == "__main__":
    run()