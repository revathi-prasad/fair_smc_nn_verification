# NeuralNetwork_Verifyer

Write a script in src as 2 examples: `mnist_verification.py` and `mountaincar_verification.py`, then code your own `run.py` file to distribute datasets.
# smc_nn_verification

## Comments
1. The original "Robustness" paper uses sound and complete method to assign active/inactive status to each neuron at the beginning, while this method assign status gradually with approximation, which is sound but not complete. Check `assert_neuron_status` function for details.
2. Use `DUAL` certificate, reduced-SSF is checked first and original SSF is then checked to find available counter-example as a non-complete solver.
3. How to improve: Other brach strategies? Other approximation strategies? with Fairness? Check normal fairness for improvement.

Questions: What should neuron_status_1 and neuron_status_2 values be?
Do we set these values based on boundary before activation? yes, we initialise values based on bounds before activation. So, what should we expect to see in these arrays?
Shouldn't nonlinear neurons array be different for both the network? Or, are they based on the bounds too? So, they wouldn't be different?