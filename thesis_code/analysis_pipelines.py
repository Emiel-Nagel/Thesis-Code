import numpy as np
from pathlib import Path

from .networks.neuron_emulation.neurons import load_neurons
from .training.recording import load_recordings, load_seeds
from .plotting import plot_performance, plot_gradients, plot_weight_matrices, plot_decays

def perform_seed_analyses(output_dir: Path, plots_dir: Path, dt: float, log) -> None:
    plots_dir.mkdir(exist_ok=True)
    layer_i = 0
    neurons, neuron_map, neuron_ranges = load_neurons(output_dir / "neurons", layer_i)
    recordings_epoch = load_recordings(output_dir, leading_dim="epochs")
    # recordings_iters = load_recordings(output_dir, leading_dim="iterations")

    weights_forward = recordings_epoch[f"weights_forward_{layer_i}"]
    weights_rec = recordings_epoch[f"weights_rec_{layer_i}"]
    plot_weight_matrices(weights_forward, None, add_ranges_to_side=False, name=f"weights_forward_{layer_i}", output_dir=plots_dir)
    plot_weight_matrices(weights_rec, neuron_ranges, add_ranges_to_side=True, name=f"weights_rec_{layer_i}", output_dir=plots_dir)

    # plot_performance(
    #     loss_train=recordings_epoch["loss_train"],
    #     acc_train=recordings_epoch["acc_train"],
    #     loss_test=recordings_epoch["loss_test"],
    #     acc_test=recordings_epoch["acc_test"],
    #     output_dir=plots_dir,
    # )

    plot_gradients(
        max_grad_rec=recordings_epoch["max_grad"], 
        avg_grad_rec=recordings_epoch["avg_grad"],
        output_dir=plots_dir,
    )

    log.info(f"Shape of decays: {recordings_epoch[f"decays_{layer_i}"]}")
    beta = recordings_epoch[f"decays_{layer_i}"].reshape(-1)
    plot_decays(np.clip(beta, 0.0, 1.0), dt, plots_dir, neuron_ranges)

def perform_run_analyses(sweep_dir: Path, plots_dir: Path, log) -> None:
    plots_dir.mkdir(exist_ok=True)
    recordings_epoch = load_seeds(sweep_dir, leading_dim="epochs")
    # recordings_iters = load_seeds(sweep_dir, leading_dim="iterations")

    plot_performance(
        loss_train=recordings_epoch["loss_train"],
        acc_train=recordings_epoch["acc_train"],
        loss_test=recordings_epoch["loss_test"],
        acc_test=recordings_epoch["acc_test"],
        output_dir=plots_dir,
    )

    log.info(f"Shape of max gradients: {recordings_epoch["max_grad"].shape}")

    plot_gradients(
        max_grad_rec=recordings_epoch["max_grad"].stack(step=("epoch", "iteration")),
        avg_grad_rec=recordings_epoch["avg_grad"].stack(step=("epoch", "iteration")),
        output_dir=plots_dir,
    )