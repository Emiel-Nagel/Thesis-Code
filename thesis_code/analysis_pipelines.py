from pathlib import Path

from .training.recording import load_recordings, load_seeds
from .plotting import plot_performance, plot_gradients

def perform_seed_analyses(output_dir: Path) -> None:
    recordings_epoch = load_seeds(output_dir, leading_dim="epochs")
    recordings_iters = load_seeds(output_dir, leading_dim="iterations")

    plot_performance(
        loss_train=recordings_epoch["loss_train"].to_numpy(),
        acc_train=recordings_epoch["acc_train"].to_numpy(),
        loss_test=recordings_epoch["loss_test"].to_numpy(),
        acc_test=recordings_epoch["acc_test"].to_numpy(),
        output_dir=output_dir,
    )

    plot_gradients(
        max_grad_rec=recordings_iters["max_grad"].to_numpy(), 
        avg_grad_rec=recordings_iters["avg_grad"].to_numpy(),
        output_dir=output_dir,
    )

def perform_run_analyses() -> ...:
    pass

    # add code to push the figures to the right places in mlflow



# def perform_analyses() -> ...:
#     recordings_epoch = load_seeds(..., leading_dim="epochs")
#     recordings_iters = load_seeds(..., leading_dim="iterations")

#     plot_performance(
#         loss_train=recordings_epoch["loss_train"].to_numpy(),
#         acc_train=recordings_epoch["acc_train"].to_numpy(),
#         loss_test=recordings_epoch["loss_test"].to_numpy(),
#         acc_test=recordings_epoch["acc_test"].to_numpy(),
#     )

#     plot_gradients(
#         max_grad_rec=recordings_iters["max_grad"].to_numpy(), 
#         avg_grad_rec=recordings_iters["avg_grad"].to_numpy(),
#     )

#     neuron_ranges = get_neuron_ranges(neurons)



#     grad_data = get_data("gradients", skip_is)
#     max_grad_rec = filter_seeds(grad_data["max_grad"], plot_seeds)
#     avg_grad_rec = filter_seeds(grad_data["avg_grad"], plot_seeds)
#     plot_gradients(max_grad_rec, avg_grad_rec)

#     neurons = get_neurons(seed=1)
#     neuron_ranges = get_neuron_ranges(neurons)

#     weights = get_data_seed("weights", seed=1)
#     print(weights.keys())
#     weight_masks = get_weight_masks(seed=1)
#     print(weight_masks.keys())
#     weights["weights_recurrent_0"] = weights["weights_recurrent_0"] * weight_masks["recurrent_mask_0"].T        # con_matrix is transposed in linears.py

#     forward_mask_1 = np.ones_like(weights["weights_forward_1"])[0]
#     forward_mask_1[:, neuron_ranges["Excitatory"][1]+1:] = 0
#     weights["weights_forward_1"] = weights["weights_forward_1"] * forward_mask_1

#     keys, datas = zip(*weights.items())
#     plot_weight_matrices(datas[0], None, add_ranges_to_side=False, name=keys[0])
#     plot_weight_matrices(datas[1], neuron_ranges, add_ranges_to_side=True, name=keys[1])
#     plot_weight_matrices(datas[2], neuron_ranges, add_ranges_to_side=False, name=keys[2])